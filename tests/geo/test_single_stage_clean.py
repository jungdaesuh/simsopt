"""Single-stage coil-clearance driver: CLI, search policy, counters and resume."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import simsoptpp
from scipy.io import netcdf_file
from scipy.optimize import minimize as scipy_minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
import constraint_table  # noqa: E402
import handoff  # noqa: E402
import run_single_stage as rss  # noqa: E402
import schema  # noqa: E402
import single_stage_objectives as sso  # noqa: E402
from simsopt._core.optimizable import load  # noqa: E402
from simsopt.field import BiotSavart, Coil, Current  # noqa: E402
from simsopt.field.coil import CurrentSum, ScaledCurrent  # noqa: E402
from simsopt.geo import SurfaceRZFourier, SurfaceXYZTensorFourier, Volume  # noqa: E402
from simsopt.geo.boozersurface import CHORD_NEWTON_ABORT_REASONS, BoozerSurface  # noqa: E402
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402

WOUT = Path(__file__).resolve().parents[1] / "test_files" / "wout_LandremanPaul2021_QA_lowres.nc"
ALLOWED_REJECTION_REASONS = {
    "step_norm_limit",
    "curvature_precheck",
    "surface_solve",
    "runaway_trial_step",
    "hardware",
    "nonfinite_evaluation",
}


def _curve(radius_m, phi, a=1.0, b=1.0, z0=0.0, quad=8):
    curve = CurveXYZFourier(quad, 1)
    c, s = math.cos(phi), math.sin(phi)
    curve.x = np.array(
        [radius_m * c, 0.0, -a * s, radius_m * s, 0.0, a * c, z0, b, 0.0]
    )
    return curve


def _synthetic_device_spec_values():
    return {
        "tf_current_hard_limit_a": 1000.0,
        "banana_current_hard_limit_a": 1000.0,
        "coil_length_target_m": 4.0,
        "coil_length_hard_limit_m": 8.0,
        "coil_length_min_fraction": 0.1,
        "coil_coil_min_dist_m": 0.05,
        "coil_plasma_min_dist_m": 0.05,
        "channel_width_binormal_m": 0.1,
        "channel_depth_normal_m": 0.1,
        "single_filament_min_bend_radius_m": 0.05,
        "finite_build_numfilaments_n": 2,
        "finite_build_numfilaments_b": 2,
        "finite_build_gapsize_n_m": 0.05,
        "finite_build_gapsize_b_m": 0.05,
        "width_min_m": 0.1,
        "width_max_m": 10.0,
        "poloidal_extent_half_width_rad": 3.0,
        "hardware_keepout_safety_margin_m": 0.05,
        "vacuum_vessel_major_radius_m": 4.0,
        "vacuum_vessel_minor_radius_m": 2.0,
        "tf_coil_count": 4,
        "tf_coil_major_radius_m": 4.0,
        "tf_coil_minor_radius_m": 0.4,
        "winding_surface_major_radius_m": 4.0,
        "winding_minor_radius_m": 1.0,
        "winding_surface_major_radius_min_m": 3.0,
        "winding_surface_major_radius_max_m": 5.0,
        "winding_minor_radius_min_m": 0.5,
        "winding_minor_radius_max_m": 1.5,
        "target_lcfs_search_min_major_radius_m": 2.0,
        "target_lcfs_search_step_m": 0.5,
        "channel_inner_radius_margin_m": 0.02,
        "tf_current_default_a": -1000.0,
        "banana_current_default_a": 1000.0,
        "volume_target_m3": 10.0,
        "toroidal_flux_s": 0.5,
        "pack_width_binormal_m": 0.1,
        "pack_depth_normal_m": 0.1,
    }


def _write_wout(path, rbtor, phi_edge):
    with netcdf_file(str(path), "w", mmap=False) as handle:
        handle.createDimension("one", 1)
        handle.createDimension("toroidal", 2)
        rbtor_data = handle.createVariable("rbtor", "d", ("one",))
        phi_data = handle.createVariable("phi", "d", ("toroidal",))
        rbtor_data[:] = [rbtor]
        phi_data[:] = [0.0, phi_edge]
        handle.sync()
    return path


def _build_packet_objects():
    field = BiotSavart(
        [
            Coil(_curve(4.0, 0.0), Current(1.0)),
            Coil(
                _curve(3.2, math.pi / 2.0, a=0.4, b=0.2, z0=0.1),
                Current(0.1),
            ),
        ]
    )
    phis = np.linspace(0.0, 1.0, 9, endpoint=False)
    thetas = np.linspace(0.0, 1.0, 9, endpoint=False)
    rz = SurfaceRZFourier(
        nfp=1,
        stellsym=True,
        mpol=1,
        ntor=0,
        quadpoints_phi=phis,
        quadpoints_theta=thetas,
    )
    rz.set_rc(0, 0, 3.0)
    rz.set_rc(1, 0, 0.5)
    rz.set_zs(1, 0, 0.5)
    surface = SurfaceXYZTensorFourier(
        mpol=2,
        ntor=0,
        stellsym=True,
        nfp=1,
        quadpoints_phi=phis,
        quadpoints_theta=thetas,
    )
    surface.least_squares_fit(np.array(rz.gamma(), dtype=float, copy=True))
    volume = Volume(surface)
    boozer = BoozerSurface(
        field,
        surface,
        volume,
        volume.J(),
        constraint_weight=1.0,
        options={"verbose": False},
    )
    result = boozer.run_code(0.1, G=simsoptpp.MU0)
    if not result["success"]:
        raise RuntimeError("synthetic surface did not solve")
    return field, boozer, result, float(volume.J())


def _write_json_file(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return Path(path)


def _copy_packet_with_results_change(source_packet, destination_dir, mutate):
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for source_file in (
        source_packet.bs_path,
        source_packet.results_path,
        source_packet.surface_path,
        source_packet.state_path,
    ):
        shutil.copy2(source_file, destination / source_file.name)
    results_path = destination / source_packet.results_path.name
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    mutate(payload)
    results_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination / source_packet.bs_path.name, destination / source_packet.surface_path.name


def _snapshot_fingerprint(snapshot):
    return (
        snapshot.x.tobytes(),
        snapshot.solve.surface_dofs.tobytes(),
        snapshot.solve.need_to_run_code,
        float(snapshot.solve.res["iota"]),
        float(snapshot.solve.res["G"]),
        tuple(entry.key for entry in snapshot.solve.chord_cache),
    )


def _problem_fingerprint(problem):
    return (
        problem.x.tobytes(),
        problem.boozer_surface.surface.get_dofs().tobytes(),
        bool(problem.boozer_surface.need_to_run_code),
        float(problem.boozer_surface.res["iota"]),
        float(problem.boozer_surface.res["G"]),
        tuple(entry.key for entry in problem.boozer_surface._chord_cache),
    )


def _successful_report():
    return sso.SurfaceSolveReport(True, 1, 0.0, False, 0, 0, {})


def _all_negative_rows(problem):
    names = tuple(problem.alm_row_names())
    count = len(names)
    dof_count = len(problem.dof_names)
    values = np.full(count, -1.0)
    grads = np.zeros((count, dof_count))
    return values, grads, values.copy(), values.copy()


def _all_negative_row_values(problem, hard_overrides=None):
    names = tuple(problem.alm_row_names())
    count = len(names)
    dof_count = len(problem.dof_names)
    values = np.full(count, -1.0)
    hard = np.full(count, -1.0)
    if hard_overrides:
        for name, value in hard_overrides.items():
            hard[names.index(name)] = value
    grads = np.zeros((count, dof_count))
    return values, grads, hard, hard.copy()


class SingleStageDriverTests(unittest.TestCase):
    """Drive the real single-stage problem on a small synthetic packet."""

    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temp.name)
        cls.spec_values = _synthetic_device_spec_values()
        cls.device_path = _write_json_file(cls.root / "device.json", cls.spec_values)
        cls.device = constraint_table.DeviceSpec(**cls.spec_values)
        cls.wout_path = WOUT
        cls.positive_wout_path = _write_wout(cls.root / "pos_wout.nc", 1.0, 0.5)
        cls.negative_wout_path = _write_wout(cls.root / "neg_wout.nc", -1.0, -0.5)
        field, boozer, result, volume = _build_packet_objects()
        fields = handoff.ResumePacketFields(
            tf_current_A=1.0,
            major_radius_m=3.0,
            toroidal_flux_s=0.5,
            banana_surf_radius_m=5.0,
            order=1,
            banana_init_current_A=0.1,
            flip_banana=False,
            coil_groups=handoff.CoilGroups(tf=(0, 1), banana=(1, 1)),
            winding_major_radius_m=4.0,
            winding_minor_radius_m=1.0,
            winding_r0_coefficient_m=4.0,
            wout_path=cls.wout_path,
            cc_threshold_m=0.05,
            curvature_threshold_inv_m=20.0,
        )
        cls.packet = handoff.write_resume_packet(
            cls.root / "packet",
            biot_savart=field,
            boozer_surface=boozer,
            iota=float(result["iota"]),
            G=float(result["G"]),
            fields=fields,
            stem="seed",
            device=cls.device,
        )
        cls.packet_volume = volume
        cls.parser = rss.build_parser()
        prepared = rss._prepare_run(cls.parser.parse_args(cls._build_argv(cls.root / "unused")))
        cls.prepared = prepared
        cls.settings = prepared.settings
        cls.problem = sso.build_single_stage_problem(
            prepared.packet, prepared.args.equilibrium_path, prepared.settings
        )
        cls.baseline_x = cls.problem.x.copy()
        cls.baseline_J, cls.baseline_dJ = cls.problem.value_and_grad(cls.baseline_x)
        cls.baseline_snapshot = cls.problem.snapshot()
        baseline_evaluation = cls.problem.last_evaluation()
        cls.baseline_dJ = np.asarray(
            baseline_evaluation.grad, dtype=np.float64
        ).copy()
        cls.baseline_thresholds = {
            name: float(value)
            for name, value in baseline_evaluation.thresholds.items()
        }

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def _winding_packet(self, root):
        self.problem.restore(self.baseline_snapshot)
        cws_surf = SurfaceRZFourier(nfp=1, stellsym=True, mpol=1, ntor=0)
        cws_surf.set_rc(0, 0, 4.0)
        cws_surf.set_rc(1, 0, 1.0)
        cws_surf.set_zs(1, 0, 1.0)
        cws_curve = CurveCWSFourierCPP(16, 1, cws_surf, G=0, H=1)
        cws_tf = self.problem.biot_savart.coils[0]
        cws_banana = Coil(cws_curve, Current(0.1))
        cws_bs = BiotSavart([cws_tf, cws_banana])
        cws_fields = dataclasses.replace(
            rss._packet_fields_for_write(self.prepared, self.problem),
            winding_r0_coefficient_m=4.0,
            winding_major_radius_m=float(cws_surf.major_radius()),
            winding_minor_radius_m=float(cws_surf.minor_radius()),
            banana_surf_radius_m=float(cws_surf.minor_radius()),
        )
        return handoff.write_resume_packet(
            root / "cws_pkt",
            biot_savart=cws_bs,
            boozer_surface=self.problem.boozer_surface,
            iota=self.prepared.packet.iota,
            G=self.prepared.packet.G,
            fields=cws_fields,
            stem="cws",
            device=self.device,
        )

    @classmethod
    def _build_argv(cls, output_root, extra=(), *, packet=None, device_path=None):
        packet = cls.packet if packet is None else packet
        return [
            "--device-spec",
            str(cls.device_path if device_path is None else device_path),
            "--equilibrium-path",
            str(cls.wout_path),
            "--resume-bs-path",
            str(packet.bs_path),
            "--resume-surface-path",
            str(packet.surface_path),
            "--nphi",
            "9",
            "--ntheta",
            "9",
            "--mpol",
            "2",
            "--ntor",
            "0",
            "--vol-target",
            repr(float(cls.packet_volume)),
            "--constraint-weight",
            "100",
            "--offgrid-flux-surface-max-bn-over-b",
            "1.0",
            "--single-stage-qs-weight",
            "0",
            "--vessel-keepout-weight",
            "0",
            *list(extra),
            "--output-root",
            str(output_root),
        ]

    def _temp_dir(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def _new_search(
        self,
        trace_directory,
        *,
        args=None,
        counters=None,
        accepted_J=None,
        accepted_dJ=None,
        on_accepted=None,
        active_step_norm_limit=None,
        trace_start_index=0,
        resume_existing=False,
    ):
        self.problem.restore(self.baseline_snapshot)
        prepared_args = args if args is not None else self.prepared.args
        counters_dict = counters if counters is not None else rss._new_run_counters()
        trace = rss._TraceWriter(
            Path(trace_directory) / "evaluation_trace.jsonl",
            start_index=trace_start_index,
            resume_existing=resume_existing,
        )
        accepted_snapshot = self.problem.snapshot()
        hook = on_accepted if on_accepted is not None else (lambda **kwargs: None)
        search = rss._SearchStep(
            problem=self.problem,
            packet=self.packet,
            settings=self.prepared.settings,
            args=prepared_args,
            counters=counters_dict,
            trace=trace,
            accepted_x=self.baseline_x,
            accepted_snapshot=accepted_snapshot,
            accepted_J=self.baseline_J if accepted_J is None else accepted_J,
            accepted_dJ=self.baseline_dJ if accepted_dJ is None else accepted_dJ,
            on_accepted=hook,
            active_step_norm_limit=active_step_norm_limit,
        )
        return search, counters_dict, trace, accepted_snapshot

    def _args_with(self, **overrides):
        args = argparse.Namespace(**vars(self.prepared.args))
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def _read_trace(self, trace):
        return [
            json.loads(line)
            for line in trace._path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _assert_state_restored(self, accepted_snapshot):
        self.assertEqual(
            _problem_fingerprint(self.problem),
            _snapshot_fingerprint(accepted_snapshot),
        )

    # --- CLI table ---------------------------------------------------------------

    def test_cli_table_defaults_and_environment_independence(self):
        parser = rss.build_parser()
        option_strings = sorted(
            option
            for action in parser._actions
            for option in action.option_strings
            if option not in ("-h", "--help")
        )
        expected = sorted(
            [
                "--device-spec", "--equilibrium-path", "--output-root", "--resume-bs-path",
                "--resume-surface-path", "--resume-solver-checkpoint",
                "--resume-solver-continuation-maxiter", "--checkpoint-every", "--init-only",
                "--allow-off-spec", "--nphi", "--ntheta", "--mpol", "--ntor", "--vol-target",
                "--constraint-weight", "--iota-target", "--boozer-stage",
                "--boozer-chord-newton-warmstart", "--offgrid-flux-surface-max-bn-over-b",
                "--banana-surf-radius", "--banana-surf-major-radius",
                "--winding-surface-free-mpol", "--winding-surface-free-ntor",
                "--winding-surface-free-r0", "--winding-surface-free-minor", "--maxiter",
                "--maxcor", "--ftol", "--gtol", "--constraint-method", "--hardware-search-mode",
                "--penalty-max-step-displacement-mm", "--alm-max-outer-iters",
                "--alm-penalty-init", "--alm-penalty-scale", "--alm-penalty-max",
                "--alm-penalty-sufficient-decrease-tau", "--alm-feas-tol", "--alm-stationarity-tol",
                "--alm-trust-radius-init", "--alm-trust-radius-min", "--alm-trust-radius-shrink",
                "--alm-trust-radius-grow", "--alm-max-inner-attempts",
                "--alm-max-subproblem-continuations", "--alm-distance-smoothing",
                "--alm-curvature-smoothing", "--alm-inner-chunk-maxiter",
                "--alm-dual-update-every-round", "--alm-fresh-rejection-reference",
                "--alm-max-step-displacement-mm", "--alm-max-step-displacement-mm-cap",
                "--lcfs-constraint-mode", "--cc-dist", "--cs-dist", "--curvature-threshold",
                "--length-target", "--single-stage-poloidal-threshold-rad",
                "--single-stage-width-min-threshold", "--single-stage-width-max-threshold",
                "--banana-current-max-A", "--single-stage-hold-banana-current", "--res-weight",
                "--iotas-weight", "--length-weight", "--cc-weight", "--cs-weight",
                "--curvature-weight", "--curvature-p-norm",
                "--single-stage-self-envelope-weight", "--single-stage-poloidal-weight",
                "--single-stage-width-weight", "--single-stage-selfint-weight",
                "--single-stage-qs-weight", "--hardware-keepout-backend",
                "--hardware-keepout-json", "--hardware-keepout-sdf-manifest",
                "--hardware-keepout-glb", "--hardware-keepout-sdf-clearance-policy",
                "--hardware-keepout-agreement-file", "--hardware-keepout-required-clearance-mm",
                "--hardware-keepout-weight", "--vessel-keepout-weight",
                "--vessel-keepout-clearance",
            ]
        )
        # --qs-seed-reference-fresh has no valid use and is not a flag, so the
        # 86-entry table leaves 85 option strings.
        self.assertEqual(len(expected), 85)
        self.assertEqual(option_strings, expected)
        self.assertNotIn("--qs-seed-reference-fresh", option_strings)
        base = [
            "--equilibrium-path",
            "a",
            "--resume-bs-path",
            "b",
            "--resume-surface-path",
            "c",
        ]
        parsed = parser.parse_args(base)
        self.assertEqual(parsed.device_spec, None)
        self.assertEqual(parsed.output_root, Path("single_stage_output"))
        self.assertEqual(str(parsed.output_root), "single_stage_output")
        self.assertIs(parsed.init_only, False)
        self.assertIs(parsed.allow_off_spec, False)
        self.assertIs(parsed.boozer_chord_newton_warmstart, False)
        self.assertEqual(parsed.nphi, 255)
        self.assertEqual(parsed.ntheta, 64)
        self.assertEqual(parsed.mpol, 8)
        self.assertEqual(parsed.ntor, 6)
        self.assertIsNone(parsed.vol_target)
        self.assertEqual(parsed.constraint_weight, 1.0)
        self.assertIsNone(parsed.iota_target)
        self.assertEqual(parsed.boozer_stage, "initial")
        self.assertEqual(parsed.offgrid_flux_surface_max_bn_over_b, 1.0e-2)
        self.assertIsNone(parsed.banana_surf_radius)
        self.assertIsNone(parsed.banana_surf_major_radius)
        self.assertEqual(parsed.winding_surface_free_mpol, 0)
        self.assertEqual(parsed.winding_surface_free_ntor, 0)
        self.assertIs(parsed.winding_surface_free_r0, False)
        self.assertIs(parsed.winding_surface_free_minor, False)
        self.assertEqual(parsed.maxiter, 300)
        self.assertEqual(parsed.constraint_method, "penalty")
        self.assertEqual(parsed.hardware_search_mode, "hard")
        self.assertEqual(parsed.penalty_max_step_displacement_mm, 0.0)
        self.assertEqual(parsed.lcfs_constraint_mode, "centered")
        self.assertIsNone(parsed.cc_dist)
        self.assertIsNone(parsed.cs_dist)
        self.assertIsNone(parsed.curvature_threshold)
        self.assertIsNone(parsed.length_target)
        self.assertIsNone(parsed.single_stage_poloidal_threshold_rad)
        self.assertIsNone(parsed.single_stage_width_min_threshold)
        self.assertIsNone(parsed.single_stage_width_max_threshold)
        self.assertIsNone(parsed.banana_current_max_A)
        self.assertIs(parsed.single_stage_hold_banana_current, False)
        self.assertEqual(parsed.res_weight, 1000.0)
        self.assertEqual(parsed.iotas_weight, 100.0)
        self.assertEqual(parsed.length_weight, 1.0)
        self.assertEqual(parsed.cc_weight, 100.0)
        self.assertEqual(parsed.cs_weight, 1.0)
        self.assertEqual(parsed.curvature_weight, 0.1)
        self.assertEqual(parsed.curvature_p_norm, 4)
        self.assertEqual(parsed.single_stage_self_envelope_weight, 0.0)
        self.assertEqual(parsed.single_stage_poloidal_weight, 1.0)
        self.assertEqual(parsed.single_stage_width_weight, 1.0)
        self.assertEqual(parsed.single_stage_selfint_weight, 1.0)
        self.assertEqual(parsed.single_stage_qs_weight, 1.0)
        self.assertEqual(parsed.hardware_keepout_backend, "none")
        self.assertEqual(parsed.hardware_keepout_sdf_clearance_policy, "validated")
        self.assertEqual(parsed.hardware_keepout_weight, 1000.0)
        self.assertEqual(parsed.vessel_keepout_weight, 1000.0)
        self.assertIsNone(parsed.vessel_keepout_clearance)
        self.assertIsNone(parsed.hardware_keepout_required_clearance_mm)
        self.assertIsNone(parsed.hardware_keepout_agreement_file)
        self.assertEqual(parsed.maxcor, 40)
        self.assertEqual(parsed.ftol, 1e-15)
        self.assertEqual(parsed.gtol, 1e-15)
        self.assertEqual(parsed.alm_max_outer_iters, 10)
        self.assertEqual(parsed.alm_penalty_init, 1.0)
        self.assertEqual(parsed.alm_penalty_scale, 10.0)
        self.assertEqual(parsed.alm_penalty_max, 1e8)
        self.assertEqual(parsed.alm_penalty_sufficient_decrease_tau, 0.5)
        self.assertEqual(parsed.alm_feas_tol, 1e-6)
        self.assertEqual(parsed.alm_stationarity_tol, 1e-6)
        self.assertEqual(parsed.alm_trust_radius_init, 0.05)
        self.assertEqual(parsed.alm_trust_radius_min, 1e-4)
        self.assertEqual(parsed.alm_trust_radius_shrink, 0.5)
        self.assertEqual(parsed.alm_trust_radius_grow, 1.5)
        self.assertEqual(parsed.alm_max_inner_attempts, 4)
        self.assertEqual(parsed.alm_max_subproblem_continuations, 20)
        self.assertEqual(parsed.alm_distance_smoothing, 0.005)
        self.assertEqual(parsed.alm_curvature_smoothing, 0.05)
        self.assertEqual(parsed.alm_inner_chunk_maxiter, 0)
        self.assertIs(parsed.alm_dual_update_every_round, False)
        self.assertIs(parsed.alm_fresh_rejection_reference, False)
        self.assertEqual(parsed.alm_max_step_displacement_mm, 1.0)
        self.assertEqual(parsed.alm_max_step_displacement_mm_cap, 4.0)
        iota_action = next(
            action for action in parser._actions if "--iota-target" in action.option_strings
        )
        self.assertIn(
            "target rotational transform; default: the resume packet's iota",
            iota_action.help,
        )
        environment = {
            "HARDWARE_SEARCH_MODE": "warn",
            "CHECKPOINT_EVERY": "9",
            "SINGLE_STAGE_SOBOLEV_ALPHA": "3.0",
            "SINGLE_STAGE_SOBOLEV_POWER": "4",
            "MAXITER": "7",
            "BOOZER_STAGE": "final",
        }
        with mock.patch.dict(os.environ, environment):
            parser_again = rss.build_parser()
            parsed_again = parser_again.parse_args(base)
        self.assertEqual(vars(parsed_again), vars(parsed))

    def test_cli_combination_checks_raise_value_error_and_write_nothing(self):
        cases = [
            (
                ["--constraint-method", "alm", "--penalty-max-step-displacement-mm", "1.0"],
                ("--penalty-max-step-displacement-mm", "--constraint-method"),
            ),
            (
                ["--resume-solver-continuation-maxiter", "2"],
                ("--resume-solver-continuation-maxiter", "--resume-solver-checkpoint"),
            ),
            (
                ["--alm-inner-chunk-maxiter", "2"],
                ("--alm-inner-chunk-maxiter", "--constraint-method alm"),
            ),
            (
                ["--alm-dual-update-every-round"],
                ("--alm-dual-update-every-round", "--constraint-method alm"),
            ),
            (
                ["--alm-fresh-rejection-reference"],
                ("--alm-fresh-rejection-reference", "--constraint-method alm"),
            ),
            (
                ["--constraint-method", "alm", "--length-weight", "1.0"],
                ("--length-weight",),
            ),
            (
                ["--resume-solver-continuation-maxiter", "0", "--resume-solver-checkpoint", str(self.root / "none.json")],
                ("--resume-solver-continuation-maxiter",),
            ),
        ]
        for extra, names in cases:
            with self.subTest(extra=extra):
                output = self._temp_dir() / "out"
                with self.assertRaises(ValueError) as caught:
                    rss.main(
                        self._build_argv(
                            output,
                            extra=extra,
                        )
                    )
                for name in names:
                    self.assertIn(name, str(caught.exception))
                self.assertFalse(output.exists())
        if alm_adapter.alm_available():
            allowed_alm_args = self.parser.parse_args(
                self._build_argv(
                    self._temp_dir() / "unused",
                    extra=["--constraint-method", "alm", "--length-weight", "0.0"],
                )
            )
            prepared = rss._prepare_run(allowed_alm_args)
            self.assertEqual(prepared.settings.weights["length"], 0.0)

    # --- Search policy -----------------------------------------------------------

    def test_search_step_norm_limit_rejection(self):
        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(
            directory, active_step_norm_limit=0.5
        )
        trial = self.baseline_x.copy()
        trial[0] += 1.0
        value, gradient = search.value_and_grad(trial)
        increment = max(abs(self.baseline_J), 1.0)
        self.assertEqual(value, self.baseline_J + increment)
        self.assertEqual(gradient.tobytes(), self.baseline_dJ.tobytes())
        self.assertEqual(counters["step_norm_rejects"], 1)
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self.assertEqual(counters["surface_solve_attempts"], 0)
        self._assert_state_restored(accepted_snapshot)
        lines = self._read_trace(trace)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["index"], 0)
        self.assertIs(lines[0]["accepted"], False)
        self.assertEqual(lines[0]["rejection_reason"], "step_norm_limit")
        self.assertIsNone(lines[0]["surface_solve_success"])
        self.assertEqual(lines[0]["chord_hits"], 0)
        self.assertEqual(lines[0]["lbfgs_fallbacks"], 0)
        self.assertEqual(lines[0]["abort_reasons"], {})

    def test_search_curvature_precheck_rejection(self):
        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(directory)
        threshold = float(self.settings.thresholds["max_curvature"])
        trial = self.baseline_x.copy()
        trial[-1] += 0.001
        with (
            mock.patch.object(rss, "_CURVATURE_TRAVERSAL_BAND_RATIO", 1.0),
            mock.patch.object(
                rss, "_max_banana_curvature", return_value=threshold * 3.0
            ),
        ):
            value, gradient = search.value_and_grad(trial)
        increment = max(abs(self.baseline_J), 1.0)
        self.assertEqual(value, self.baseline_J + increment)
        self.assertEqual(gradient.tobytes(), self.baseline_dJ.tobytes())
        self.assertEqual(counters["curvature_precheck_rejects"], 1)
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self.assertEqual(counters["surface_solve_attempts"], 0)
        self._assert_state_restored(accepted_snapshot)
        lines = self._read_trace(trace)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["rejection_reason"], "curvature_precheck")
        self.assertIs(lines[0]["accepted"], False)
        self.assertIsNone(lines[0]["surface_solve_success"])

    def test_curvature_precheck_disabled_at_defaults_solves_then_hardware_decides(self):
        trial = self.baseline_x.copy()
        trial[0] += 1.0e-5
        excursion = float(np.linalg.norm(trial - self.baseline_x))
        sloped_increment = max(abs(self.baseline_J), 1.0) * (
            1.0 + excursion / 0.02
        )
        problem = self.problem
        threshold = float(self.settings.thresholds["max_curvature"])
        hard_rows = _all_negative_row_values(
            problem, hard_overrides={"max_curvature": 1.0}
        )[2]
        for mode in ("hard", "warn"):
            with self.subTest(mode=mode):
                directory = self._temp_dir()
                args = self._args_with(hardware_search_mode=mode)
                search, counters, trace, accepted_snapshot = self._new_search(
                    directory, args=args
                )
                with (
                    mock.patch.object(
                        rss, "_max_banana_curvature", return_value=threshold * 2.0
                    ),
                    mock.patch.object(
                        problem, "_hard_row_values", return_value=hard_rows
                    ),
                ):
                    value, gradient = search.value_and_grad(trial)
                    trial_evaluation = problem.last_evaluation()
                self.assertEqual(counters["curvature_precheck_rejects"], 0)
                self.assertEqual(counters["surface_solve_attempts"], 1)
                self.assertEqual(counters["surface_solve_successes"], 1)
                line = self._read_trace(trace)[0]
                self.assertIs(line["surface_solve_success"], True)
                if mode == "warn":
                    self.assertEqual(counters["hardware_rejects"], 0)
                    self.assertEqual(value, trial_evaluation.value)
                    self.assertEqual(
                        gradient.tobytes(), trial_evaluation.grad.tobytes()
                    )
                    self.assertIs(line["accepted"], True)
                    self.assertIsNone(line["rejection_reason"])
                else:
                    self.assertEqual(counters["hardware_rejects"], 1)
                    self.assertEqual(value, self.baseline_J + sloped_increment)
                    self.assertEqual(gradient.tobytes(), self.baseline_dJ.tobytes())
                    self.assertIs(line["accepted"], False)
                    self.assertEqual(line["rejection_reason"], "hardware")
                    self._assert_state_restored(accepted_snapshot)

    def test_search_surface_solve_rejection(self):
        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(directory)
        trial = self.baseline_x.copy()
        trial[0] += 0.02
        excursion = float(np.linalg.norm(trial - self.baseline_x))
        expected_increment = max(abs(self.baseline_J), 1.0) * (
            1.0 + excursion / 0.02
        )
        with mock.patch.object(
            self.problem.boozer_surface,
            "run_code",
            return_value={"success": False},
        ):
            value, gradient = search.value_and_grad(trial)
        self.assertEqual(value, self.baseline_J + expected_increment)
        self.assertEqual(gradient.tobytes(), self.baseline_dJ.tobytes())
        self.assertEqual(counters["surface_solve_attempts"], 1)
        self.assertEqual(counters["surface_solve_failures"], 1)
        self.assertEqual(counters["surface_solve_successes"], 0)
        self.assertEqual(counters["surface_solve_rejects"], 1)
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self._assert_state_restored(accepted_snapshot)
        lines = self._read_trace(trace)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["rejection_reason"], "surface_solve")
        self.assertIs(lines[0]["accepted"], False)
        self.assertIs(lines[0]["surface_solve_success"], False)

    def test_search_runaway_trial_rejection_and_limit(self):
        class Scored(Exception):
            pass

        problem = self.problem
        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(directory)
        trial = self.baseline_x.copy()
        trial[0] += rss._RUNAWAY_TRIAL_STEP_NORM + 1.0e-6
        excursion = float(np.linalg.norm(trial - self.baseline_x))
        expected_increment = max(abs(self.baseline_J), 1.0) * (
            1.0 + excursion / 0.02
        )
        with (
            mock.patch.object(
                problem, "_solve", return_value=_successful_report()
            ),
            mock.patch.object(
                problem._terms["res"], "value", side_effect=Scored
            ),
        ):
            value, gradient = search.value_and_grad(trial)
        self.assertEqual(value, self.baseline_J + expected_increment)
        self.assertEqual(gradient.tobytes(), self.baseline_dJ.tobytes())
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self.assertEqual(counters["surface_solve_attempts"], 1)
        self.assertEqual(counters["surface_solve_successes"], 1)
        self.assertEqual(counters["surface_solve_rejects"], 0)
        self._assert_state_restored(accepted_snapshot)
        lines = self._read_trace(trace)
        self.assertEqual(lines[0]["rejection_reason"], "runaway_trial_step")
        self.assertIs(lines[0]["accepted"], False)
        self.assertIs(lines[0]["surface_solve_success"], True)

        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(directory)
        trial = self.baseline_x.copy()
        trial[0] += rss._RUNAWAY_TRIAL_STEP_NORM
        with (
            mock.patch.object(
                problem, "_solve", return_value=_successful_report()
            ),
            mock.patch.object(
                problem._terms["res"], "value", side_effect=Scored
            ),
        ):
            with self.assertRaises(Scored):
                search.value_and_grad(trial)
        self.assertEqual(counters["invalid_state_rejects_total"], 0)
        self._assert_state_restored(accepted_snapshot)

    def test_search_hardware_rejection_warning_and_adaptive_modes(self):
        trial = self.baseline_x.copy()
        trial[0] += 1.0e-5
        excursion = float(np.linalg.norm(trial - self.baseline_x))
        sloped_increment = max(abs(self.baseline_J), 1.0) * (
            1.0 + excursion / 0.02
        )
        problem = self.problem
        hard_rows = _all_negative_row_values(
            problem, hard_overrides={"coil_coil_spacing": 1.0}
        )[2]

        def run(mode):
            directory = self._temp_dir()
            args = self._args_with(hardware_search_mode=mode)
            search, counters, trace, accepted_snapshot = self._new_search(
                directory, args=args
            )
            with mock.patch.object(
                problem, "_hard_row_values", return_value=hard_rows
            ):
                value, gradient = search.value_and_grad(trial)
                trial_evaluation = problem.last_evaluation()
            return (
                search,
                counters,
                trace,
                accepted_snapshot,
                value,
                gradient,
                trial_evaluation,
            )

        (
            hard_search,
            hard_counters,
            hard_trace,
            hard_snapshot,
            hard_value,
            hard_grad,
            _hard_evaluation,
        ) = run("hard")
        self.assertEqual(hard_value, self.baseline_J + sloped_increment)
        self.assertEqual(hard_grad.tobytes(), self.baseline_dJ.tobytes())
        self.assertEqual(hard_counters["hardware_rejects"], 1)
        self.assertEqual(hard_counters["invalid_state_rejects_total"], 1)
        self._assert_state_restored(hard_snapshot)
        hard_line = self._read_trace(hard_trace)[0]
        self.assertEqual(hard_line["rejection_reason"], "hardware")
        self.assertIs(hard_line["accepted"], False)
        self.assertIs(hard_line["surface_solve_success"], True)

        (
            adaptive_search,
            adaptive_counters,
            adaptive_trace,
            adaptive_snapshot,
            adaptive_value,
            adaptive_grad,
            _adaptive_evaluation,
        ) = run("adaptive")
        self.assertEqual(adaptive_value, hard_value)
        self.assertEqual(adaptive_grad.tobytes(), hard_grad.tobytes())
        self.assertEqual(
            adaptive_counters["hardware_rejects"],
            hard_counters["hardware_rejects"],
        )
        self.assertEqual(
            adaptive_counters["invalid_state_rejects_total"],
            hard_counters["invalid_state_rejects_total"],
        )
        self._assert_state_restored(adaptive_snapshot)
        self.assertEqual(
            self._read_trace(adaptive_trace)[0]["rejection_reason"], "hardware"
        )

        (
            warn_search,
            warn_counters,
            warn_trace,
            warn_snapshot,
            warn_value,
            warn_grad,
            warn_evaluation,
        ) = run("warn")
        self.assertEqual(warn_value, warn_evaluation.value)
        self.assertEqual(warn_grad.tobytes(), warn_evaluation.grad.tobytes())
        self.assertIsNotNone(warn_search._last_successful_trial)
        self.assertEqual(warn_counters["hardware_rejects"], 0)
        self.assertEqual(warn_counters["invalid_state_rejects_total"], 0)
        warn_line = self._read_trace(warn_trace)[0]
        self.assertEqual(warn_line["rejection_reason"], None)
        self.assertIs(warn_line["accepted"], True)
        self.assertIs(warn_line["surface_solve_success"], True)

    # --- L-BFGS-B history --------------------------------------------------------

    def test_rejected_trial_leaves_next_accepted_iterate_unchanged(self):
        trial_rejected = self.baseline_x.copy()
        trial_rejected[0] += 0.0005
        trial_next = self.baseline_x.copy()
        trial_next[0] += 0.001
        problem = self.problem
        hard_rows = _all_negative_row_values(
            problem, hard_overrides={"coil_coil_spacing": 1.0}
        )[2]
        all_negative = _all_negative_row_values(problem)[2]

        def row_hard_values(thresholds):
            del thresholds
            current = np.asarray(problem.x, dtype=np.float64)
            if np.array_equal(current, trial_rejected):
                return hard_rows
            return all_negative

        def make_run(insert_rejection):
            directory = self._temp_dir()
            accepted_calls = []
            search, counters, trace, accepted_snapshot = self._new_search(
                directory,
                on_accepted=lambda **kwargs: accepted_calls.append(
                    (kwargs["x"].copy(), kwargs["J"], kwargs["dJ"].copy())
                ),
            )
            with mock.patch.object(
                problem, "_hard_row_values", side_effect=row_hard_values
            ):
                value0, grad0 = search.value_and_grad(self.baseline_x)
                search.accept_callback(self.baseline_x)
                rejected_return = None
                if insert_rejection:
                    rejected_return = search.value_and_grad(trial_rejected)
                value_next, grad_next = search.value_and_grad(trial_next)
                search.accept_callback(trial_next)
            return (
                search,
                counters,
                trace,
                accepted_calls,
                rejected_return,
                (value0, grad0),
                (value_next, grad_next),
            )

        baseline = make_run(False)
        inserted = make_run(True)
        baseline_search, baseline_counters, baseline_trace, baseline_calls, _r, values0, values_next = baseline
        inserted_search, inserted_counters, inserted_trace, inserted_calls, rejected, _i0, inserted_next = inserted
        self.assertEqual(len(baseline_calls), 2)
        self.assertEqual(len(inserted_calls), 2)
        for base_call, injected_call in zip(baseline_calls, inserted_calls):
            self.assertEqual(base_call[0].tobytes(), injected_call[0].tobytes())
            self.assertEqual(base_call[1], injected_call[1])
            self.assertEqual(base_call[2].tobytes(), injected_call[2].tobytes())
        self.assertEqual(
            baseline_search.accepted_x.tobytes(),
            inserted_search.accepted_x.tobytes(),
        )
        self.assertEqual(values_next[0], inserted_next[0])
        self.assertEqual(values_next[1].tobytes(), inserted_next[1].tobytes())
        self.assertIsNotNone(rejected)
        self.assertGreater(rejected[0], inserted_calls[0][1])
        self.assertEqual(
            rejected[1].tobytes(), inserted_calls[0][2].tobytes()
        )
        self.assertEqual(inserted_counters["hardware_rejects"], 1)
        self.assertEqual(baseline_counters["hardware_rejects"], 0)
        baseline_lines = self._read_trace(baseline_trace)
        inserted_lines = self._read_trace(inserted_trace)
        self.assertEqual(len(baseline_lines), 2)
        self.assertEqual(len(inserted_lines), 3)
        self.assertEqual(
            inserted_lines[1]["rejection_reason"], "hardware"
        )
        accepted_inserted = [
            line for line in inserted_lines if line["accepted"] is True
        ]
        accepted_baseline = [
            line for line in baseline_lines if line["accepted"] is True
        ]
        self.assertEqual(len(accepted_inserted), len(accepted_baseline))

    # --- Optimizer entry and interception seam ----------------------------------

    def test_winding_limits_in_both_optimizers(self):
        """A tight device corridor must survive every displacement box and export."""
        root = self._temp_dir()
        packet = self._winding_packet(root)
        spec = dict(
            self.spec_values, winding_surface_major_radius_min_m=3.999999,
            winding_minor_radius_min_m=0.999999, winding_minor_radius_max_m=1.0,
        )
        device_path = _write_json_file(root / "tight.json", spec)
        limits = {
            "rc(0,0)": (3.999999, 5.0),
            "rc(1,0)": (0.999999, 1.0),
            "zs(1,0)": (0.999999, 1.0),
        }
        flags = [
            "--allow-off-spec", "--hardware-search-mode", "warn", "--maxiter", "2",
            "--winding-surface-free-r0", "--winding-surface-free-minor",
        ]

        def run(mode, extra=()):
            return rss.main(self._build_argv(
                root / mode, [*flags, *extra], packet=packet, device_path=device_path
            ))

        for mode, extra in (
            ("penalty", []),
            ("boxed", ["--penalty-max-step-displacement-mm", "1"]),
            ("alm", ["--constraint-method", "alm", "--length-weight", "0"]),
        ):
            with self.subTest(mode=mode):
                if mode == "alm" and not alm_adapter.alm_available():
                    self.skipTest("requires optional simsopt-alm")
                with (
                    mock.patch.object(rss, "minimize", wraps=scipy_minimize) as penalty,
                    mock.patch.object(alm_adapter, "run_alm", wraps=alm_adapter.run_alm) as alm,
                ):
                    self.assertEqual(run(mode, extra), 0)
                if mode == "alm":
                    optimizer = alm.call_args.args[0]
                    boxes = [optimizer.base_bounds]
                else:
                    optimizer = penalty.call_args.args[0].__self__
                    boxes = [call.kwargs["bounds"] for call in penalty.call_args_list]
                names = [name.rsplit(":", 1)[-1] for name in optimizer.dof_names]
                self.assertTrue(limits.keys() <= set(names))
                for bounds in boxes:
                    self.assertIsNotNone(bounds)
                    self.assertEqual(len(bounds), len(names))
                    for name, pair in zip(names, bounds):
                        if mode != "boxed":
                            self.assertEqual(pair, limits.get(name, (None, None)))
                        elif name in limits:
                            self.assertEqual(pair[0], limits[name][0])
                            self.assertLessEqual(pair[1], limits[name][1])
                    if mode == "boxed":
                        self.assertLess(bounds[names.index("rc(0,0)")][1], 5.0)
                field = load(str(root / mode / "final_packet" / "biot_savart_opt.json"))
                surface = field.coils[1].curve.surf
                for name, (lower, upper) in limits.items():
                    self.assertGreaterEqual(surface.get(name), lower)
                    self.assertLessEqual(surface.get(name), upper)

                if mode == "penalty":
                    checkpoint = json.loads((root / mode / "solver_state_checkpoint.json").read_text())
                    bad_x = checkpoint["accepted_incumbent"]["x"]
                    bad_x[names.index("zs(1,0)")] = np.nextafter(1.0, 2.0)
                    bad = _write_json_file(root / "bad.json", checkpoint)
                    with self.assertRaisesRegex(ValueError, "outside.*bounds"):
                        run("resume", ["--resume-solver-checkpoint", str(bad)])
                    self.assertFalse((root / "resume").exists())

        spec["winding_surface_major_radius_min_m"] = np.nextafter(4.0, 5.0)
        _write_json_file(device_path, spec)
        with self.assertRaisesRegex(ValueError, "outside.*bounds"):
            run("seed")
        self.assertFalse((root / "seed").exists())

    def test_penalty_entry_exposes_search_attributes_through_minimize(self):
        record = {}
        captured = {}
        original_build = sso.build_single_stage_problem

        def build_wrapper(*args, **kwargs):
            problem = original_build(*args, **kwargs)
            captured["problem"] = problem
            return problem

        def spy_minimize(fun, x0, **kwargs):
            record["fun"] = fun
            record["x0"] = np.asarray(x0, dtype=np.float64).copy()
            record["kwargs"] = dict(kwargs)
            value, gradient = fun(x0)
            record["value"] = value
            record["gradient"] = gradient
            kwargs["callback"](x0)
            return SimpleNamespace(
                x=np.asarray(x0, dtype=np.float64).copy(),
                fun=value,
                nit=0,
                success=True,
                status=0,
                message="spy_minimize",
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "penalty_spy"
            with (
                mock.patch.object(
                    sso, "build_single_stage_problem", side_effect=build_wrapper
                ),
                mock.patch.object(rss, "minimize", side_effect=spy_minimize),
            ):
                rc = rss.main(self._build_argv(output, extra=["--maxiter", "1"]))
            self.assertEqual(rc, 0)
            problem = captured["problem"]
            fun = record["fun"]
            self.assertIs(fun.__self__.problem, problem)
            self.assertEqual(fun.__self__.dof_names, problem.dof_names)
            self.assertEqual(
                set(fun.__self__.term_values()), set(problem.term_values())
            )
            self.assertEqual(fun.__self__.term_values(), problem.term_values())
            self.assertIs(record["kwargs"]["jac"], True)
            self.assertEqual(record["kwargs"]["method"], "L-BFGS-B")
            self.assertEqual(record["kwargs"]["options"]["maxiter"], 1)
            self.assertTrue((output / "results.json").is_file())
            self.assertTrue((output / "final_packet" / "biot_savart_opt.json").is_file())

    def test_capped_penalty_entry_exposes_search_attributes(self):
        record = {}
        captured = {}
        original_build = sso.build_single_stage_problem

        def build_wrapper(*args, **kwargs):
            problem = original_build(*args, **kwargs)
            captured["problem"] = problem
            return problem

        def spy_minimize(fun, x0, **kwargs):
            record["fun"] = fun
            record["x0"] = np.asarray(x0, dtype=np.float64).copy()
            record["kwargs"] = dict(kwargs)
            record["term_values"] = dict(fun.__self__.term_values())
            record["dof_names"] = fun.__self__.dof_names
            return SimpleNamespace(
                x=np.asarray(x0, dtype=np.float64).copy(),
                fun=0.0,
                nit=0,
                success=True,
                status=0,
                message="spy_capped",
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capped_spy"
            with (
                mock.patch.object(
                    sso, "build_single_stage_problem", side_effect=build_wrapper
                ),
                mock.patch.object(rss, "minimize", side_effect=spy_minimize),
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--maxiter",
                            "1",
                            "--penalty-max-step-displacement-mm",
                            "1.0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            problem = captured["problem"]
            self.assertIsInstance(record["fun"].__self__, rss._SearchStep)
            self.assertEqual(record["dof_names"], problem.dof_names)
            self.assertEqual(record["term_values"], problem.term_values())
            self.assertEqual(record["kwargs"]["method"], "L-BFGS-B")
            self.assertIs(record["kwargs"]["jac"], True)
            self.assertEqual(record["kwargs"]["options"]["maxiter"], 1)
            self.assertEqual(len(record["kwargs"]["bounds"]), len(problem.dof_names))

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_entry_calls_adapter_run_alm_module_attribute(self):
        record = {}

        def fake_run_alm(problem, controls, *, callbacks=alm_adapter.AlmCallbacks(), resume=None):
            record["problem"] = problem
            record["controls"] = controls
            record["callbacks"] = callbacks
            record["resume"] = resume
            raw = problem.evaluate(problem.x0)
            record["raw"] = raw
            return SimpleNamespace(
                x=np.array(problem.x0, dtype=np.float64, copy=True),
                success=False,
                termination_reason="fake_termination",
                solver_termination_reason="fake_termination",
                unusable_evaluations=0,
                usable_evaluations_away_from_x0=0,
                nit=0,
                best_feasible_x=None,
                restored_best_feasible=False,
                results_fields=lambda: {"ALM_SCHEMA_VERSION": "fake_schema"},
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "alm_spy"
            with mock.patch.object(alm_adapter, "run_alm", side_effect=fake_run_alm):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--maxiter",
                            "1",
                            "--alm-max-step-displacement-mm",
                            "0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            problem = record["problem"]
            self.assertIsInstance(problem, alm_adapter.AlmProblem)
            self.assertEqual(problem.stage, "single_stage")
            self.assertEqual(len(problem.dof_names), problem.x0.size)
            self.assertGreater(len(problem.dof_names), 0)
            self.assertEqual(problem.row_names, self.problem.alm_row_names())
            self.assertIsNone(problem.dof_scale)
            self.assertIsInstance(record["raw"], alm_adapter.RawEvaluation)
            self.assertTrue(callable(record["callbacks"].on_accepted))
            self.assertTrue(callable(record["callbacks"].on_outer_boundary))
            self.assertIsNone(record["resume"])
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["ALM_SCHEMA_VERSION"], "fake_schema")
            self.assertFalse(results["OPTIMIZER_SUCCESS"])

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_accepted_budget_stop_reports_full_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "alm_budget"
            rc = rss.main(
                self._build_argv(
                    output,
                    extra=[
                        "--constraint-method",
                        "alm",
                        "--length-weight",
                        "0",
                        "--alm-max-outer-iters",
                        "4",
                        "--maxiter",
                        "1",
                        "--hardware-search-mode",
                        "warn",
                        "--curvature-threshold",
                        "8.0",
                        "--iota-target",
                        "0.3",
                    ],
                )
            )
            self.assertEqual(rc, 0)
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(results["SEARCH_STEP_IT"], 1)
            self.assertFalse(results["OPTIMIZER_SUCCESS"])
            self.assertEqual(
                results["ALM_TERMINATION_REASON"], "process_budget_exhausted"
            )
            self.assertEqual(
                results["ALM_SOLVER_TERMINATION_REASON"],
                "process_budget_exhausted",
            )
            expected_alm_keys = {
                "ALM_SCHEMA_VERSION",
                "ALM_SCALE_RULES_DIGEST",
                "ALM_SUCCESS",
                "ALM_CONVERGED_TO_TOLERANCES",
                "ALM_TERMINATION_REASON",
                "ALM_SOLVER_TERMINATION_REASON",
                "ALM_UNUSABLE_EVALUATIONS",
                "ALM_USABLE_EVALUATIONS_AWAY_FROM_X0",
                "ALM_OUTER_ITERATIONS",
                "ALM_NIT",
                "ALM_CONSTRAINT_NAMES",
                "ALM_RAW_CONSTRAINT_VALUES",
                "ALM_NORMALIZED_CONSTRAINT_VALUES",
                "ALM_CONSTRAINT_SCALES",
                "ALM_CONSTRAINT_SCALE_SOURCES",
                "ALM_MULTIPLIERS",
                "ALM_PENALTY",
                "ALM_RESTORED_BEST_FEASIBLE",
                "ALM_BEST_FEASIBLE_X",
                "ALM_HISTORY_LENGTH",
            }
            self.assertEqual(
                {key for key in results if key.startswith("ALM_")},
                expected_alm_keys,
            )

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_hard_hardware_row_violation_is_rejected_as_in_donor(self):
        trial = self.baseline_x.copy()
        trial[0] += 1.0e-5
        captured = {}
        original_evaluate = sso.SingleStageProblem.evaluate_alm_raw

        def evaluate_wrapper(problem, x, *, reject_solved=None):
            raw = original_evaluate(problem, x, reject_solved=reject_solved)
            if not raw.rejected and np.array_equal(
                np.asarray(x, dtype=np.float64), trial
            ):
                captured["trial_values"] = np.array(raw.values, copy=True)
                captured["trial_thresholds"] = dict(raw.thresholds)
                index = raw.row_names.index("coil_coil_spacing")
                captured["hard_index"] = index
                hard = np.array(raw.hard_values, dtype=float, copy=True)
                hard[index] = 1.0
                raw = dataclasses.replace(raw, hard_values=hard)
            return raw

        def fake_run_alm(
            problem,
            controls,
            *,
            callbacks=alm_adapter.AlmCallbacks(),
            resume=None,
        ):
            del controls, callbacks, resume
            captured["raw_start"] = problem.evaluate(problem.x0)
            captured["raw_hard"] = problem.evaluate(trial)
            return SimpleNamespace(
                x=np.array(problem.x0, dtype=np.float64, copy=True),
                success=False,
                termination_reason="fake_termination",
                solver_termination_reason="fake_termination",
                unusable_evaluations=0,
                usable_evaluations_away_from_x0=0,
                nit=0,
                best_feasible_x=None,
                restored_best_feasible=False,
                results_fields=lambda: {"ALM_SCHEMA_VERSION": "fake_schema"},
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "alm_hardware_reject"
            with (
                mock.patch.object(
                    sso.SingleStageProblem,
                    "evaluate_alm_raw",
                    new=evaluate_wrapper,
                ),
                mock.patch.object(
                    alm_adapter, "run_alm", side_effect=fake_run_alm
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--maxiter",
                            "1",
                            "--alm-max-step-displacement-mm",
                            "0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            self.assertFalse(captured["raw_start"].rejected)
            raw_hard = captured["raw_hard"]
            self.assertTrue(raw_hard.rejected)
            self.assertEqual(
                raw_hard.diagnostics["rejected_reason"], "hardware"
            )
            self.assertTrue(
                np.array_equal(raw_hard.values, captured["trial_values"])
            )
            self.assertEqual(
                dict(raw_hard.thresholds), captured["trial_thresholds"]
            )
            self.assertEqual(
                raw_hard.hard_values[captured["hard_index"]], 1.0
            )
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(results["SEARCH_STEP_HARDWARE_REJECTS"], 1)
            self.assertEqual(results["INVALID_STATE_REJECTS_TOTAL"], 1)
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"], 2
            )
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_SUCCESSES"], 2
            )
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"], 0)
            trace_lines = [
                json.loads(line)
                for line in (output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(trace_lines), 2)
            self.assertEqual(
                trace_lines[1]["rejection_reason"], "hardware"
            )
            self.assertIs(trace_lines[1]["accepted"], False)
            self.assertIs(trace_lines[1]["surface_solve_success"], True)

    def test_alm_step_norm_gate_rejects_before_solve(self):
        directory = self._temp_dir()
        args = self._args_with(constraint_method="alm")
        search, counters, trace, accepted_snapshot = self._new_search(
            directory, args=args, active_step_norm_limit=0.5
        )
        trial = self.baseline_x.copy()
        trial[0] += 1.0
        raw = search.evaluate_alm(trial)
        self.assertTrue(raw.rejected)
        self.assertEqual(
            raw.diagnostics["rejected_reason"], "step_norm_limit"
        )
        self.assertEqual(raw.row_names, self.problem.alm_row_names())
        self.assertTrue(np.all(np.isnan(raw.values)))
        self.assertEqual(counters["step_norm_rejects"], 1)
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self.assertEqual(counters["surface_solve_attempts"], 0)
        self._assert_state_restored(accepted_snapshot)
        lines = self._read_trace(trace)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["rejection_reason"], "step_norm_limit")
        self.assertIs(lines[0]["accepted"], False)
        self.assertIsNone(lines[0]["surface_solve_success"])
        self.assertEqual(lines[0]["chord_hits"], 0)

    def test_alm_trial_restores_accepted_surface_before_solve(self):
        directory = self._temp_dir()
        args = self._args_with(constraint_method="alm")
        search, counters, trace, accepted_snapshot = self._new_search(
            directory, args=args
        )
        problem = self.problem
        problem.restore(accepted_snapshot)
        accepted_dofs = problem.boozer_surface.surface.get_dofs().copy()
        accepted_iota = float(problem.boozer_surface.res["iota"])
        accepted_G = float(problem.boozer_surface.res["G"])
        problem.boozer_surface.surface.set_dofs(
            accepted_dofs + 0.01 * np.ones_like(accepted_dofs)
        )
        problem.boozer_surface.res["iota"] = accepted_iota + 0.25
        problem.boozer_surface.res["G"] = accepted_G + 1.0
        self.assertNotEqual(
            problem.boozer_surface.surface.get_dofs().tobytes(),
            accepted_dofs.tobytes(),
        )
        seen = []
        original_evaluate = sso.SingleStageProblem.evaluate_alm_raw

        def evaluate_spy(problem_arg, x, *, reject_solved=None):
            seen.append(
                (
                    problem_arg.boozer_surface.surface.get_dofs().copy(),
                    float(problem_arg.boozer_surface.res["iota"]),
                    float(problem_arg.boozer_surface.res["G"]),
                )
            )
            return original_evaluate(
                problem_arg, x, reject_solved=reject_solved
            )

        trial = self.baseline_x.copy()
        trial[0] += 1.0e-5
        try:
            with mock.patch.object(
                sso.SingleStageProblem,
                "evaluate_alm_raw",
                new=evaluate_spy,
            ):
                raw = search.evaluate_alm(trial)
        finally:
            problem.restore(self.baseline_snapshot)
        self.assertFalse(raw.rejected)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0].tobytes(), accepted_dofs.tobytes())
        self.assertEqual(seen[0][1], accepted_iota)
        self.assertEqual(seen[0][2], accepted_G)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_acceptance_updates_restored_surface_state(self):
        captured = {}
        original_evaluate = sso.SingleStageProblem.evaluate_alm_raw
        original_build = sso.build_single_stage_problem
        entries = []

        def build_wrapper(*args, **kwargs):
            problem = original_build(*args, **kwargs)
            captured["problem"] = problem
            return problem

        def evaluate_spy(problem, x, *, reject_solved=None):
            entries.append(
                (
                    problem.boozer_surface.surface.get_dofs().copy(),
                    float(problem.boozer_surface.res["iota"]),
                    float(problem.boozer_surface.res["G"]),
                )
            )
            return original_evaluate(problem, x, reject_solved=reject_solved)

        def fake_run_alm(
            problem,
            controls,
            *,
            callbacks=alm_adapter.AlmCallbacks(),
            resume=None,
        ):
            del controls, resume
            backend = captured["problem"]
            raw_start = problem.evaluate(problem.x0)
            self.assertFalse(raw_start.rejected)
            callbacks.on_accepted(
                np.array(problem.x0, dtype=np.float64, copy=True), None
            )
            expected = (
                backend.boozer_surface.surface.get_dofs().copy(),
                float(backend.boozer_surface.res["iota"]),
                float(backend.boozer_surface.res["G"]),
            )
            captured["expected"] = expected
            backend.boozer_surface.surface.set_dofs(
                expected[0] + 0.01 * np.ones_like(expected[0])
            )
            backend.boozer_surface.res["iota"] = expected[1] + 0.25
            backend.boozer_surface.res["G"] = expected[2] + 1.0
            trial = np.array(problem.x0, dtype=np.float64, copy=True)
            trial[0] += 1.0e-5
            raw_trial = problem.evaluate(trial)
            self.assertFalse(raw_trial.rejected)
            return SimpleNamespace(
                x=np.array(problem.x0, dtype=np.float64, copy=True),
                success=False,
                termination_reason="fake_termination",
                solver_termination_reason="fake_termination",
                unusable_evaluations=0,
                usable_evaluations_away_from_x0=0,
                nit=0,
                best_feasible_x=None,
                restored_best_feasible=False,
                results_fields=lambda: {"ALM_SCHEMA_VERSION": "fake_schema"},
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "alm_accept_restore"
            with (
                mock.patch.object(
                    sso,
                    "build_single_stage_problem",
                    side_effect=build_wrapper,
                ),
                mock.patch.object(
                    sso.SingleStageProblem,
                    "evaluate_alm_raw",
                    new=evaluate_spy,
                ),
                mock.patch.object(
                    alm_adapter, "run_alm", side_effect=fake_run_alm
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--maxiter",
                            "5",
                            "--alm-max-step-displacement-mm",
                            "0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(len(entries), 2)
            expected = captured["expected"]
            self.assertEqual(entries[1][0].tobytes(), expected[0].tobytes())
            self.assertEqual(entries[1][1], expected[1])
            self.assertEqual(entries[1][2], expected[2])
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(results["SEARCH_STEP_IT"], 1)
            summary = json.loads(
                (output / "best_feasible" / "best_feasible_results.json")
                .read_text(encoding="utf-8")
            )
            self.assertIn("row_values", summary)
            self.assertEqual(
                set(summary["row_values"]), set(self.problem.alm_row_names())
            )

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_runaway_trial_is_rejected_unscored(self):
        class Scored(Exception):
            pass

        build = sso.build_single_stage_problem(
            self.prepared.packet,
            self.prepared.args.equilibrium_path,
            self.prepared.settings,
        )
        far = np.asarray(build.x, dtype=np.float64).copy()
        far[0] += rss._RUNAWAY_TRIAL_STEP_NORM + 1.0e-6
        original_value = build._terms["res"].value

        def guarded_value():
            if np.array_equal(np.asarray(build.biot_savart.x), far):
                raise Scored("runaway trial was scored")
            return original_value()

        captured = {}

        def fake_run_alm(
            problem,
            controls,
            *,
            callbacks=alm_adapter.AlmCallbacks(),
            resume=None,
        ):
            del controls, callbacks, resume
            raw_start = problem.evaluate(problem.x0)
            raw_far = problem.evaluate(far)
            captured["raw_start"] = raw_start
            captured["raw_far"] = raw_far
            return SimpleNamespace(
                x=np.array(problem.x0, dtype=np.float64, copy=True),
                success=False,
                termination_reason="fake_termination",
                solver_termination_reason="fake_termination",
                unusable_evaluations=0,
                usable_evaluations_away_from_x0=0,
                nit=0,
                best_feasible_x=None,
                restored_best_feasible=False,
                results_fields=lambda: {"ALM_SCHEMA_VERSION": "fake_schema"},
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "alm_runaway"
            with (
                mock.patch.object(
                    sso,
                    "build_single_stage_problem",
                    return_value=build,
                ),
                mock.patch.object(
                    build, "_solve", return_value=_successful_report()
                ),
                mock.patch.object(
                    build._terms["res"], "value", side_effect=guarded_value
                ),
                mock.patch.object(
                    alm_adapter, "run_alm", side_effect=fake_run_alm
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--maxiter",
                            "1",
                            "--alm-max-step-displacement-mm",
                            "0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            self.assertFalse(captured["raw_start"].rejected)
            self.assertTrue(captured["raw_far"].rejected)
            self.assertEqual(
                captured["raw_far"].diagnostics["rejected_reason"],
                "runaway_trial_step",
            )
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(results["INVALID_STATE_REJECTS_TOTAL"], 1)
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"], 2)
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_SUCCESSES"], 2)
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"], 0)
            trace_lines = [
                json.loads(line)
                for line in (output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(trace_lines), 2)
            self.assertEqual(trace_lines[1]["rejection_reason"], "runaway_trial_step")
            self.assertIs(trace_lines[1]["surface_solve_success"], True)
            self.assertIs(trace_lines[1]["accepted"], False)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_nonfinite_evaluation_has_own_trace_reason_and_counter(self):
        original_evaluate = sso.SingleStageProblem.evaluate_alm_raw

        def evaluate_wrapper(problem, x, *, reject_solved=None):
            raw = original_evaluate(problem, x, reject_solved=reject_solved)
            if np.array_equal(np.asarray(x, dtype=np.float64), self.baseline_x):
                return raw
            return alm_adapter.RawEvaluation(
                base_value=math.nan,
                base_grad=np.full(
                    len(problem.dof_names), math.nan, dtype=np.float64
                ),
                row_names=problem.alm_row_names(),
                values=np.full(len(problem.alm_row_names()), math.nan),
                grads=np.full(
                    (len(problem.alm_row_names()), len(problem.dof_names)),
                    math.nan,
                ),
                hard_values=np.full(len(problem.alm_row_names()), math.nan),
                dual_update_values=np.full(
                    len(problem.alm_row_names()), math.nan
                ),
                thresholds=dict(raw.thresholds),
                rejected=True,
                diagnostics={"rejected_reason": "nonfinite_evaluation"},
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "alm_nonfinite"
            with mock.patch.object(
                sso.SingleStageProblem,
                "evaluate_alm_raw",
                new=evaluate_wrapper,
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--alm-max-outer-iters",
                            "1",
                            "--maxiter",
                            "2",
                            "--hardware-search-mode",
                            "warn",
                            "--curvature-threshold",
                            "8.0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertGreater(
                results["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], 0
            )
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"], 0)
            self.assertGreater(results["ALM_UNUSABLE_EVALUATIONS"], 0)
            trace_lines = [
                json.loads(line)
                for line in (output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            nonfinite_lines = [
                line
                for line in trace_lines
                if line["rejection_reason"] == "nonfinite_evaluation"
            ]
            self.assertGreater(len(nonfinite_lines), 0)
            for line in nonfinite_lines:
                self.assertIs(line["surface_solve_success"], True)
            for line in trace_lines:
                self.assertNotIn(line["rejection_reason"], ("surface_solve",))

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_warmstart_cache_survives_acceptances(self):
        extra = [
            "--constraint-method",
            "alm",
            "--length-weight",
            "0",
            "--maxiter",
            "5",
            "--alm-max-step-displacement-mm",
            "0",
            "--boozer-chord-newton-warmstart",
        ]
        real_restore = sso.SingleStageProblem.restore

        def keep_live_chord_cache(problem, snapshot):
            live_cache = list(problem.boozer_surface._chord_cache)
            real_restore(problem, snapshot)
            problem.boozer_surface._chord_cache = live_cache

        def fake_run_alm(
            problem,
            controls,
            *,
            callbacks=alm_adapter.AlmCallbacks(),
            resume=None,
        ):
            del controls, resume
            raw_start = problem.evaluate(problem.x0)
            self.assertFalse(raw_start.rejected)
            callbacks.on_accepted(
                np.array(problem.x0, dtype=np.float64, copy=True), None
            )
            trial = np.array(problem.x0, dtype=np.float64, copy=True)
            trial[0] += 1.0e-5
            raw_trial = problem.evaluate(trial)
            self.assertFalse(raw_trial.rejected)
            return SimpleNamespace(
                x=np.array(problem.x0, dtype=np.float64, copy=True),
                success=False,
                termination_reason="fake_termination",
                solver_termination_reason="fake_termination",
                unusable_evaluations=0,
                usable_evaluations_away_from_x0=0,
                nit=0,
                best_feasible_x=None,
                restored_best_feasible=False,
                results_fields=lambda: {"ALM_SCHEMA_VERSION": "fake_schema"},
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixed_output = root / "fixed"
            with mock.patch.object(
                alm_adapter, "run_alm", side_effect=fake_run_alm
            ):
                rc = rss.main(self._build_argv(fixed_output, extra=extra))
            self.assertEqual(rc, 0)
            reference_output = root / "live_cache_reference"
            with (
                mock.patch.object(
                    alm_adapter, "run_alm", side_effect=fake_run_alm
                ),
                mock.patch.object(
                    sso.SingleStageProblem,
                    "restore",
                    keep_live_chord_cache,
                ),
            ):
                rc = rss.main(self._build_argv(reference_output, extra=extra))
            self.assertEqual(rc, 0)
            fixed_trace = [
                json.loads(line)
                for line in (fixed_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            reference_trace = [
                json.loads(line)
                for line in (reference_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(fixed_trace), 2)
            self.assertEqual(len(reference_trace), 2)
            self.assertIs(fixed_trace[0]["accepted"], True)
            for line in fixed_trace[1:]:
                self.assertEqual(
                    line["abort_reasons"].get("no_cached_plu", 0), 0
                )
                self.assertEqual(line["lbfgs_fallbacks"], 0)
            self.assertEqual(
                [line["chord_hits"] for line in fixed_trace],
                [line["chord_hits"] for line in reference_trace],
            )
            self.assertTrue(all(line["chord_hits"] == 1 for line in fixed_trace))
            fixed_results = json.loads(
                (fixed_output / "results.json").read_text(encoding="utf-8")
            )
            reference_results = json.loads(
                (reference_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                fixed_results["BOOZER_CHORD_HITS"],
                reference_results["BOOZER_CHORD_HITS"],
            )
            self.assertEqual(fixed_results["BOOZER_LBFGS_FALLBACKS"], 0)

    # --- Counters and trace ------------------------------------------------------

    def test_counters_and_trace_match_native_chord_statistics(self):
        captured = {}
        original_build = sso.build_single_stage_problem

        def build_wrapper(*args, **kwargs):
            problem = original_build(*args, **kwargs)
            captured["problem"] = problem
            return problem

        original_initial_context = rss._initial_context

        def initial_context_wrapper(*args, **kwargs):
            context, override = original_initial_context(*args, **kwargs)
            captured["baseline_stats"] = context.stats_start
            return context, override

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trace_run"
            with (
                mock.patch.object(
                    sso, "build_single_stage_problem", side_effect=build_wrapper
                ),
                mock.patch.object(
                    rss,
                    "_initial_context",
                    side_effect=initial_context_wrapper,
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--maxiter",
                            "2",
                            "--boozer-chord-newton-warmstart",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            trace_lines = [
                json.loads(line)
                for line in (output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertGreater(len(trace_lines), 0)
            self.assertEqual(
                [line["index"] for line in trace_lines],
                list(range(len(trace_lines))),
            )
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"],
                sum(1 for line in trace_lines if line["surface_solve_success"] is not None),
            )
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_SUCCESSES"],
                sum(1 for line in trace_lines if line["surface_solve_success"] is True),
            )
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_FAILURES"],
                sum(1 for line in trace_lines if line["surface_solve_success"] is False),
            )
            self.assertEqual(
                results["INVALID_STATE_REJECTS_TOTAL"],
                sum(1 for line in trace_lines if line["accepted"] is False),
            )
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"],
                sum(1 for line in trace_lines if line["rejection_reason"] == "surface_solve"),
            )
            self.assertEqual(
                results["SEARCH_STEP_HARDWARE_REJECTS"],
                sum(1 for line in trace_lines if line["rejection_reason"] == "hardware"),
            )
            self.assertEqual(
                results["SEARCH_STEP_STEP_NORM_REJECTS"],
                sum(1 for line in trace_lines if line["rejection_reason"] == "step_norm_limit"),
            )
            self.assertEqual(
                results["SEARCH_STEP_CURVATURE_PRECHECK_REJECTS"],
                sum(1 for line in trace_lines if line["rejection_reason"] == "curvature_precheck"),
            )
            for line in trace_lines:
                if line["accepted"]:
                    self.assertIsNone(line["rejection_reason"])
                    self.assertIs(line["surface_solve_success"], True)
                else:
                    self.assertIn(line["rejection_reason"], ALLOWED_REJECTION_REASONS)
                    if line["rejection_reason"] == "surface_solve":
                        self.assertIs(line["surface_solve_success"], False)
                    elif line["rejection_reason"] in ("step_norm_limit", "curvature_precheck"):
                        self.assertIsNone(line["surface_solve_success"])
                    else:
                        self.assertIs(line["surface_solve_success"], True)
            trace_hits = sum(line["chord_hits"] for line in trace_lines)
            trace_fallbacks = sum(line["lbfgs_fallbacks"] for line in trace_lines)
            trace_abort = {reason: 0 for reason in CHORD_NEWTON_ABORT_REASONS}
            for line in trace_lines:
                for reason, count in line["abort_reasons"].items():
                    trace_abort[reason] += count
            self.assertEqual(results["BOOZER_CHORD_HITS"], trace_hits)
            self.assertEqual(results["BOOZER_LBFGS_FALLBACKS"], trace_fallbacks)
            self.assertEqual(results["BOOZER_CHORD_ABORT_REASONS"], trace_abort)
            self.assertEqual(
                set(results["BOOZER_CHORD_ABORT_REASONS"]),
                set(CHORD_NEWTON_ABORT_REASONS),
            )
            problem = captured["problem"]
            delta = rss._stats_delta(
                captured["baseline_stats"],
                rss._stats_snapshot(problem.boozer_surface),
            )
            self.assertEqual(delta[0], trace_hits)
            self.assertEqual(delta[1], trace_fallbacks)
            self.assertEqual(delta[2], trace_abort)
            self.assertGreater(trace_hits + trace_fallbacks, 0)

    # --- Warm-start wiring -------------------------------------------------------

    def test_warmstart_flag_wiring_on_and_off(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                captured = {}
                original_build = sso.build_single_stage_problem

                def build_wrapper(*args, **kwargs):
                    problem = original_build(*args, **kwargs)
                    captured["problem"] = problem
                    return problem

                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / ("warm_on" if enabled else "warm_off")
                    extra = ["--maxiter", "1"]
                    if enabled:
                        extra.append("--boozer-chord-newton-warmstart")
                    with mock.patch.object(
                        sso, "build_single_stage_problem", side_effect=build_wrapper
                    ):
                        rc = rss.main(self._build_argv(output, extra=extra))
                    self.assertEqual(rc, 0)
                    results = json.loads(
                        (output / "results.json").read_text(encoding="utf-8")
                    )
                    problem = captured["problem"]
                    self.assertIs(
                        results["BOOZER_CHORD_NEWTON_WARMSTART"], enabled
                    )
                    self.assertIs(
                        bool(
                            problem.boozer_surface.options.get(
                                "chord_newton_warmstart"
                            )
                        ),
                        enabled,
                    )
                    self.assertEqual(problem.boozer_surface.boozer_type, "ls")
                    if enabled:
                        self.assertGreater(results["BOOZER_CHORD_HITS"], 0)
                        self.assertEqual(
                            results["BOOZER_CHORD_HITS"]
                            + results["BOOZER_LBFGS_FALLBACKS"],
                            results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"],
                        )
                    else:
                        self.assertEqual(results["BOOZER_CHORD_HITS"], 0)
                        self.assertEqual(results["BOOZER_LBFGS_FALLBACKS"], 0)
                        self.assertTrue(
                            all(
                                value == 0
                                for value in results[
                                    "BOOZER_CHORD_ABORT_REASONS"
                                ].values()
                            )
                        )
                        trace_lines = [
                            json.loads(line)
                            for line in (
                                output / "evaluation_trace.jsonl"
                            )
                            .read_text(encoding="utf-8")
                            .splitlines()
                        ]
                        for line in trace_lines:
                            self.assertEqual(line["chord_hits"], 0)
                            self.assertEqual(line["lbfgs_fallbacks"], 0)
                            self.assertEqual(line["abort_reasons"], {})

    # --- Checkpoint and resume ---------------------------------------------------

    def _deterministic_penalty_minimize(self, recorder):
        def fake_minimize(fun, x0, *, jac, method, bounds=None, callback=None, options=None):
            del x0, jac, method, bounds
            search = fun.__self__
            iterations = int(options["maxiter"])
            for _ in range(iterations):
                trial = search.accepted_x.copy()
                trial[0] += 1.0e-5
                value, gradient = fun(trial)
                if not search._last_trial_success:
                    raise RuntimeError(
                        f"deterministic step was rejected: {value} {gradient}"
                    )
                callback(trial)
                recorder.append(trial.copy())
            return SimpleNamespace(
                x=search.accepted_x.copy(),
                fun=search.accepted_J,
                nit=iterations,
                success=True,
                status=0,
                message="deterministic_minimize",
            )

        return fake_minimize

    def test_penalty_checkpoint_resume_matches_uninterrupted_run(self):
        uninterrupted_records = []
        stop_records = []
        resume_records = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uninterrupted_output = root / "uninterrupted"
            with mock.patch.object(
                rss,
                "minimize",
                side_effect=self._deterministic_penalty_minimize(
                    uninterrupted_records
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        uninterrupted_output, extra=["--maxiter", "4"]
                    )
                )
            self.assertEqual(rc, 0)
            stop_output = root / "stop_resume"
            with mock.patch.object(
                rss,
                "minimize",
                side_effect=self._deterministic_penalty_minimize(stop_records),
            ):
                rc = rss.main(
                    self._build_argv(
                        stop_output,
                        extra=["--maxiter", "2", "--checkpoint-every", "1"],
                    )
                )
            self.assertEqual(rc, 0)
            checkpoint_path = stop_output / "solver_state_checkpoint.json"
            self.assertTrue(checkpoint_path.is_file())
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(checkpoint.keys()),
                sorted(
                    [
                        "schema_version",
                        "constraint_method",
                        "resume_packet_identity",
                        "requested_maxiter",
                        "runtime_maxiter",
                        "remaining_maxiter",
                        "runtime_inner_maxiter",
                        "remaining_inner_maxiter",
                        "accepted_iterations",
                        "accepted_boozer_stage",
                        "accepted_incumbent",
                        "best_feasible",
                        "run_counters",
                        "out_dir_iter",
                        "scale_rules_digest",
                        "realized_scales",
                        "resume_policy_digest",
                        "trace_next_index",
                    ]
                ),
            )
            self.assertEqual(
                checkpoint["schema_version"], "coil_clearance_single_stage_solver_v1"
            )
            self.assertEqual(checkpoint["accepted_iterations"], 2)
            self.assertEqual(checkpoint["trace_next_index"], 2)
            for iteration in (1, 2):
                folder = stop_output / f"checkpoint_{iteration}"
                self.assertTrue(folder.is_dir())
                loaded_packet = handoff.load_resume_packet(
                    folder / "biot_savart_opt.json",
                    folder / "single_stage_boozer_surface.json",
                    allow_off_spec=False,
                    device=self.device,
                )
                self.assertEqual(loaded_packet.schema_version, 1)
                sidecar_path = folder / handoff.CHECKPOINT_SEED_SIDECAR_FILENAME
                self.assertTrue(sidecar_path.is_file())
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                self.assertEqual(sidecar["CHECKPOINT_ITERATION"], iteration)
                self._assert_no_absolute_paths(sidecar)
            trace_before = [
                json.loads(line)
                for line in (stop_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(trace_before), 2)
            with mock.patch.object(
                rss,
                "minimize",
                side_effect=self._deterministic_penalty_minimize(resume_records),
            ):
                rc = rss.main(
                    self._build_argv(
                        stop_output,
                        extra=[
                            "--maxiter",
                            "2",
                            "--checkpoint-every",
                            "1",
                            "--resume-solver-checkpoint",
                            str(checkpoint_path),
                            "--resume-solver-continuation-maxiter",
                            "2",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            trace_after = [
                json.loads(line)
                for line in (stop_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(trace_after), 4)
            self.assertEqual(
                [line["index"] for line in trace_after], [0, 1, 2, 3]
            )
            self.assertEqual(
                [entry.tobytes() for entry in uninterrupted_records],
                [entry.tobytes() for entry in stop_records + resume_records],
            )
            uninterrupted_results = json.loads(
                (uninterrupted_output / "results.json").read_text(encoding="utf-8")
            )
            resumed_results = json.loads(
                (stop_output / "results.json").read_text(encoding="utf-8")
            )
            for key in (
                "SEARCH_STEP_IT",
                "SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS",
                "SEARCH_STEP_SURFACE_SOLVE_SUCCESSES",
                "INVALID_STATE_REJECTS_TOTAL",
                "SEARCH_STEP_HARDWARE_REJECTS",
                "SEARCH_STEP_SURFACE_SOLVE_REJECTS",
                "FINAL_OBJECTIVE_J",
                "OPTIMIZER_SUCCESS",
                "TERMINATION_MESSAGE",
            ):
                self.assertEqual(resumed_results[key], uninterrupted_results[key])
            self._assert_no_absolute_paths(checkpoint)
            self._assert_no_absolute_paths(resumed_results)

    def test_penalty_kill_after_trial_resumes_same_folder(self):
        extra = ["--maxiter", "2", "--checkpoint-every", "1"]

        def read_trace(path):
            return [
                json.loads(line)
                for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uninterrupted_output = root / "uninterrupted"
            uninterrupted_records = []
            with mock.patch.object(
                rss,
                "minimize",
                side_effect=self._deterministic_penalty_minimize(
                    uninterrupted_records
                ),
            ):
                rc = rss.main(
                    self._build_argv(uninterrupted_output, extra=extra)
                )
            self.assertEqual(rc, 0)
            uninterrupted_results = json.loads(
                (uninterrupted_output / "results.json").read_text(encoding="utf-8")
            )

            stopped_output = root / "stopped"
            stop_records = []

            def killing_minimize(
                fun,
                x0,
                *,
                jac,
                method,
                bounds=None,
                callback=None,
                options=None,
            ):
                del x0, jac, method, bounds, options
                search = fun.__self__
                trial = search.accepted_x.copy()
                trial[0] += 1.0e-5
                value, gradient = fun(trial)
                if not search._last_trial_success:
                    raise RuntimeError(f"first trial rejected: {value} {gradient}")
                callback(trial)
                stop_records.append(trial.copy())
                trial_two = search.accepted_x.copy()
                trial_two[0] += 1.0e-5
                value, gradient = fun(trial_two)
                if not search._last_trial_success:
                    raise RuntimeError(f"second trial rejected: {value} {gradient}")
                raise RuntimeError("killed after trial")

            with mock.patch.object(
                rss, "minimize", side_effect=killing_minimize
            ):
                with self.assertRaises(RuntimeError) as caught:
                    rss.main(self._build_argv(stopped_output, extra=extra))
            self.assertIn("killed after trial", str(caught.exception))
            checkpoint_path = stopped_output / "solver_state_checkpoint.json"
            checkpoint = json.loads(
                checkpoint_path.read_text(encoding="utf-8")
            )
            stopped_trace = read_trace(
                stopped_output / "evaluation_trace.jsonl"
            )
            self.assertEqual(checkpoint["accepted_iterations"], 1)
            self.assertEqual(checkpoint["trace_next_index"], 1)
            self.assertGreater(len(stopped_trace), checkpoint["trace_next_index"])

            resume_records = []
            with mock.patch.object(
                rss,
                "minimize",
                side_effect=self._deterministic_penalty_minimize(resume_records),
            ):
                rc = rss.main(
                    self._build_argv(
                        stopped_output,
                        extra=[
                            *extra,
                            "--resume-solver-checkpoint",
                            str(checkpoint_path),
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            resumed_trace = read_trace(
                stopped_output / "evaluation_trace.jsonl"
            )
            self.assertEqual(
                [line["index"] for line in resumed_trace],
                list(range(len(resumed_trace))),
            )
            self.assertEqual(len(resumed_trace), 2)
            self.assertEqual(
                [entry.tobytes() for entry in stop_records + resume_records],
                [entry.tobytes() for entry in uninterrupted_records],
            )
            resumed_results = json.loads(
                (stopped_output / "results.json").read_text(encoding="utf-8")
            )
            for key in (
                "SEARCH_STEP_IT",
                "SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS",
                "SEARCH_STEP_SURFACE_SOLVE_SUCCESSES",
                "INVALID_STATE_REJECTS_TOTAL",
                "FINAL_OBJECTIVE_J",
                "OPTIMIZER_SUCCESS",
                "TERMINATION_MESSAGE",
            ):
                self.assertEqual(resumed_results[key], uninterrupted_results[key])
            final_checkpoint = json.loads(
                (stopped_output / "solver_state_checkpoint.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(final_checkpoint["trace_next_index"], 2)

    def _assert_no_absolute_paths(self, payload):
        if isinstance(payload, dict):
            for key, value in payload.items():
                self.assertIsInstance(key, str)
                self._assert_no_absolute_paths(value)
        elif isinstance(payload, list):
            for item in payload:
                self._assert_no_absolute_paths(item)
        elif isinstance(payload, str):
            self.assertFalse(os.path.isabs(payload))
            self.assertNotIn("/", payload)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_checkpoint_resume_matches_uninterrupted_run(self):
        base_extra = [
            "--constraint-method",
            "alm",
            "--length-weight",
            "0",
            "--alm-max-outer-iters",
            "2",
            "--maxiter",
            "5",
            "--checkpoint-every",
            "1",
            "--hardware-search-mode",
            "warn",
            "--curvature-threshold",
            "8.0",
        ]
        real_run_alm = alm_adapter.run_alm

        def recording_run_alm(records):
            def wrapper(problem, controls, *, callbacks=alm_adapter.AlmCallbacks(), resume=None):
                original_accepted = callbacks.on_accepted

                def on_accepted(x, terms):
                    records.append(np.array(x, dtype=np.float64, copy=True))
                    if original_accepted is not None:
                        original_accepted(x, terms)

                wrapped_callbacks = alm_adapter.AlmCallbacks(
                    on_accepted=on_accepted,
                    on_outer_boundary=callbacks.on_outer_boundary,
                    on_inner_iterate=callbacks.on_inner_iterate,
                )
                return real_run_alm(
                    problem,
                    controls,
                    callbacks=wrapped_callbacks,
                    resume=resume,
                )

            return wrapper

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stop_output = root / "stop_alm"
            stop_records = []
            original_write = alm_adapter.write_alm_partial_state
            calls = []

            def stop_after_boundary(out_dir, checkpoint):
                path = original_write(out_dir, checkpoint)
                calls.append(path)
                if len(calls) == 2:
                    raise RuntimeError("stop after first outer boundary")
                return path

            with (
                mock.patch.object(
                    alm_adapter,
                    "run_alm",
                    side_effect=recording_run_alm(stop_records),
                ),
                mock.patch.object(
                    alm_adapter,
                    "write_alm_partial_state",
                    side_effect=stop_after_boundary,
                ),
            ):
                with self.assertRaises(RuntimeError):
                    rss.main(
                        self._build_argv(
                            stop_output, extra=base_extra
                        )
                    )
            checkpoint_path = stop_output / "solver_state_checkpoint.json"
            self.assertTrue(checkpoint_path.is_file())
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertIn("alm", checkpoint)
            self.assertIs(
                checkpoint["alm"]["resume_policy"]["resume_eligible"], True
            )
            self.assertTrue((stop_output / "alm_state.partial.json").is_file())
            stop_trace = [
                json.loads(line)
                for line in (stop_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(stop_trace), checkpoint["trace_next_index"])
            resume_output = root / "resume_alm"
            resume_records = []
            with mock.patch.object(
                alm_adapter,
                "run_alm",
                side_effect=recording_run_alm(resume_records),
            ):
                rc = rss.main(
                    self._build_argv(
                        resume_output,
                        extra=[
                            *base_extra,
                            "--resume-solver-checkpoint",
                            str(checkpoint_path),
                            "--resume-solver-continuation-maxiter",
                            "5",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            uninterrupted_output = root / "uninterrupted_alm"
            uninterrupted_records = []
            with mock.patch.object(
                alm_adapter,
                "run_alm",
                side_effect=recording_run_alm(uninterrupted_records),
            ):
                rc = rss.main(
                    self._build_argv(
                        uninterrupted_output, extra=base_extra
                    )
                )
            self.assertEqual(rc, 0)
            stop_and_resume = stop_records + resume_records
            self.assertGreater(len(uninterrupted_records), 0)
            self.assertEqual(
                [entry.tobytes() for entry in stop_and_resume],
                [entry.tobytes() for entry in uninterrupted_records],
            )
            resumed_results = json.loads(
                (resume_output / "results.json").read_text(encoding="utf-8")
            )
            uninterrupted_results = json.loads(
                (uninterrupted_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                resumed_results["TERMINATION_MESSAGE"],
                uninterrupted_results["TERMINATION_MESSAGE"],
            )
            self.assertEqual(
                resumed_results["ALM_TERMINATION_REASON"],
                uninterrupted_results["ALM_TERMINATION_REASON"],
            )
            self.assertEqual(
                resumed_results["SEARCH_STEP_IT"],
                len(uninterrupted_records),
            )
            resume_trace = [
                json.loads(line)
                for line in (resume_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertTrue(resume_trace)
            self.assertEqual(
                resume_trace[0]["index"], checkpoint["trace_next_index"]
            )
            self.assertEqual(
                [line["index"] for line in resume_trace],
                list(
                    range(
                        checkpoint["trace_next_index"],
                        checkpoint["trace_next_index"] + len(resume_trace),
                    )
                ),
            )
            final_checkpoint = json.loads(
                (resume_output / "solver_state_checkpoint.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertGreaterEqual(
                final_checkpoint["trace_next_index"],
                checkpoint["trace_next_index"],
            )
            self.assertLessEqual(
                final_checkpoint["trace_next_index"],
                checkpoint["trace_next_index"] + len(resume_trace),
            )
            self.assertEqual(
                resumed_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"],
                uninterrupted_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"] + 1,
            )
            uninterrupted_trace = [
                json.loads(line)
                for line in (uninterrupted_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            accepted_trace_count = sum(
                1 for line in uninterrupted_trace if line["accepted"] is True
            )
            self.assertEqual(accepted_trace_count, len(uninterrupted_records))
            for line in uninterrupted_trace:
                if line["accepted"]:
                    self.assertIsNone(line["rejection_reason"])
                    self.assertIs(line["surface_solve_success"], True)
            self._assert_no_absolute_paths(final_checkpoint)
            self._assert_no_absolute_paths(resumed_results)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_inner_acceptance_resume_matches_uninterrupted_run(self):
        base_extra = [
            "--constraint-method",
            "alm",
            "--length-weight",
            "0",
            "--alm-max-outer-iters",
            "2",
            "--maxiter",
            "5",
            "--checkpoint-every",
            "1",
            "--hardware-search-mode",
            "warn",
            "--curvature-threshold",
            "8.0",
        ]
        real_run_alm = alm_adapter.run_alm

        def recording_run_alm(records, stop_state=None):
            def wrapper(
                problem,
                controls,
                *,
                callbacks=alm_adapter.AlmCallbacks(),
                resume=None,
            ):
                original_accepted = callbacks.on_accepted
                original_boundary = callbacks.on_outer_boundary
                boundary_accept_counts = []

                def on_outer_boundary(checkpoint):
                    if original_boundary is not None:
                        original_boundary(checkpoint)
                    boundary_accept_counts.append(len(records))

                def on_accepted(x, terms):
                    records.append(np.array(x, dtype=np.float64, copy=True))
                    if original_accepted is not None:
                        original_accepted(x, terms)
                    if (
                        stop_state is not None
                        and len(boundary_accept_counts) >= 2
                        and len(records) > boundary_accept_counts[-1]
                    ):
                        stop_state["boundary_accepts"] = boundary_accept_counts[-1]
                        raise RuntimeError("stop after inner acceptance")

                wrapped_callbacks = alm_adapter.AlmCallbacks(
                    on_accepted=on_accepted,
                    on_outer_boundary=on_outer_boundary,
                    on_inner_iterate=callbacks.on_inner_iterate,
                )
                return real_run_alm(
                    problem,
                    controls,
                    callbacks=wrapped_callbacks,
                    resume=resume,
                )

            return wrapper

        def read_json(path):
            return json.loads(Path(path).read_text(encoding="utf-8"))

        def read_trace(path):
            return [
                json.loads(line)
                for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uninterrupted_output = root / "uninterrupted"
            uninterrupted_records = []
            with mock.patch.object(
                alm_adapter,
                "run_alm",
                side_effect=recording_run_alm(uninterrupted_records),
            ):
                rc = rss.main(
                    self._build_argv(uninterrupted_output, extra=base_extra)
                )
            self.assertEqual(rc, 0)
            uninterrupted_results = read_json(uninterrupted_output / "results.json")
            uninterrupted_trace = read_trace(
                uninterrupted_output / "evaluation_trace.jsonl"
            )

            stopped_output = root / "stopped"
            stop_records = []
            stop_state = {"boundary_accepts": 0}
            with mock.patch.object(
                alm_adapter,
                "run_alm",
                side_effect=recording_run_alm(stop_records, stop_state=stop_state),
            ):
                with self.assertRaises(RuntimeError) as caught:
                    rss.main(self._build_argv(stopped_output, extra=base_extra))
            self.assertIn("stop after inner acceptance", str(caught.exception))
            checkpoint_path = stopped_output / "solver_state_checkpoint.json"
            checkpoint = read_json(checkpoint_path)
            self.assertIs(
                checkpoint["alm"]["resume_policy"]["resume_eligible"], True
            )
            self.assertEqual(
                checkpoint["accepted_iterations"], stop_state["boundary_accepts"]
            )
            stopped_trace = read_trace(stopped_output / "evaluation_trace.jsonl")
            self.assertGreater(len(stopped_trace), checkpoint["trace_next_index"])

            resume_records = []
            with mock.patch.object(
                alm_adapter,
                "run_alm",
                side_effect=recording_run_alm(resume_records),
            ):
                rc = rss.main(
                    self._build_argv(
                        stopped_output,
                        extra=[
                            *base_extra,
                            "--resume-solver-checkpoint",
                            str(checkpoint_path),
                            "--resume-solver-continuation-maxiter",
                            "5",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            resumed_results = read_json(stopped_output / "results.json")
            resumed_trace = read_trace(stopped_output / "evaluation_trace.jsonl")
            self.assertEqual(
                [line["index"] for line in resumed_trace],
                list(range(len(resumed_trace))),
            )
            self.assertEqual(
                len(resumed_trace), len(uninterrupted_trace) + 1
            )
            boundary_accepts = stop_state["boundary_accepts"]
            combined = stop_records[:boundary_accepts] + resume_records
            self.assertEqual(
                [entry.tobytes() for entry in combined],
                [entry.tobytes() for entry in uninterrupted_records],
            )
            for key in (
                "SEARCH_STEP_IT",
                "FINAL_OBJECTIVE_J",
                "OPTIMIZER_SUCCESS",
                "TERMINATION_MESSAGE",
                "ALM_TERMINATION_REASON",
                "ALM_SOLVER_TERMINATION_REASON",
                "INVALID_STATE_REJECTS_TOTAL",
                "SEARCH_STEP_HARDWARE_REJECTS",
                "SEARCH_STEP_SURFACE_SOLVE_REJECTS",
            ):
                self.assertEqual(resumed_results[key], uninterrupted_results[key])
            self.assertEqual(
                resumed_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"],
                uninterrupted_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"] + 1,
            )

    # --- Resume refusals ---------------------------------------------------------

    def test_resume_refusals_raise_before_evaluation_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_output = root / "source"

            def quick_minimize(fun, x0, *, jac, method, bounds=None, callback=None, options=None):
                del x0, jac, method, bounds, options
                search = fun.__self__
                trial = search.accepted_x.copy()
                trial[0] += 1.0e-5
                value, gradient = fun(trial)
                del value, gradient
                callback(trial)
                return SimpleNamespace(
                    x=search.accepted_x.copy(),
                    fun=search.accepted_J,
                    nit=1,
                    success=True,
                    status=0,
                    message="quick",
                )

            with mock.patch.object(rss, "minimize", side_effect=quick_minimize):
                rc = rss.main(
                    self._build_argv(
                        source_output,
                        extra=["--maxiter", "1", "--checkpoint-every", "1"],
                    )
                )
            self.assertEqual(rc, 0)
            source_checkpoint_path = source_output / "solver_state_checkpoint.json"
            original_checkpoint = json.loads(
                source_checkpoint_path.read_text(encoding="utf-8")
            )
            self.assertTrue(original_checkpoint["realized_scales"])

            def run_refusal(checkpoint_payload, *, extra=(), packet_paths=None, message=""):
                checkpoint_file = root / f"checkpoint_{len(list(root.glob('refuse_*')))}.json"
                checkpoint_file.write_text(
                    json.dumps(checkpoint_payload, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                output = root / f"refuse_{len(list(root.glob('refuse_*')))}"
                argv = self._build_argv(
                    output,
                    extra=[
                        "--resume-solver-checkpoint",
                        str(checkpoint_file),
                        *list(extra),
                    ],
                )
                if packet_paths is not None:
                    bs_path, surface_path = packet_paths
                    for index, value in enumerate(argv):
                        if value == "--resume-bs-path":
                            argv[index + 1] = str(bs_path)
                        if value == "--resume-surface-path":
                            argv[index + 1] = str(surface_path)
                with mock.patch.object(
                    sso.SingleStageProblem,
                    "value_and_grad",
                    side_effect=AssertionError("value_and_grad ran"),
                ) as evaluated:
                    with self.assertRaises(ValueError) as caught:
                        rss.main(argv)
                evaluated.assert_not_called()
                self.assertIn(message, str(caught.exception))
                self.assertFalse(output.exists())

            # Changed threshold flag -> resume policy digest mismatch.
            run_refusal(
                copy.deepcopy(original_checkpoint),
                extra=["--cc-dist", "0.06"],
                message="resume_policy_digest",
            )
            # Changed packet -> packet identity mismatch.
            altered_packet_bs, altered_packet_surface = _copy_packet_with_results_change(
                self.packet,
                root / "altered_packet",
                lambda payload: payload.__setitem__("MAJOR_RADIUS", 3.1),
            )
            run_refusal(
                copy.deepcopy(original_checkpoint),
                packet_paths=(altered_packet_bs, altered_packet_surface),
                message="resume_packet_identity",
            )
            # Changed scale-rules digest.
            mutated = copy.deepcopy(original_checkpoint)
            mutated["scale_rules_digest"] = "0" * 64
            run_refusal(mutated, message="scale_rules_digest")
            # Doctored realized scale.
            mutated = copy.deepcopy(original_checkpoint)
            row = sorted(mutated["realized_scales"])[0]
            mutated["realized_scales"][row] = float(
                np.nextafter(mutated["realized_scales"][row], np.inf)
            )
            run_refusal(mutated, message=row)
            # Donor schema string.
            mutated = copy.deepcopy(original_checkpoint)
            mutated["schema_version"] = "frontier_solver_checkpoint_v5"
            run_refusal(mutated, message="schema_version")
            # Unknown checkpoint key.
            mutated = copy.deepcopy(original_checkpoint)
            mutated["unexpected_extra_key"] = 1
            run_refusal(mutated, message="unexpected_extra_key")

    # --- Off-spec label ----------------------------------------------------------

    def test_off_spec_wout_current_and_packet_triggers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Run WOUT convention mismatch, without and with --allow-off-spec.
            output = root / "wout_refused"
            with self.assertRaises(ValueError) as caught:
                rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--equilibrium-path",
                            str(self.negative_wout_path),
                            "--init-only",
                        ],
                    )
                )
            self.assertIn("--allow-off-spec", str(caught.exception))
            self.assertFalse(output.exists())
            output = root / "wout_allowed"
            rc = rss.main(
                self._build_argv(
                    output,
                    extra=[
                        "--equilibrium-path",
                        str(self.negative_wout_path),
                        "--allow-off-spec",
                        "--init-only",
                    ],
                )
            )
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertIs(results["OFF_SPEC_RUN"], True)
            self.assertEqual(results["OFF_SPEC_REASONS"], ["wout_convention"])
            self.assertEqual(results["WOUT_CONVENTION"], "signed_cw")
            self.assertIs(results["WOUT_OFF_SPEC"], True)

            # Banana current cap above the DeviceSpec limit.
            output = root / "current_refused"
            with self.assertRaises(ValueError) as caught:
                rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--banana-current-max-A",
                            "2000.0",
                            "--init-only",
                        ],
                    )
                )
            self.assertIn("allow", str(caught.exception))
            self.assertFalse(output.exists())
            output = root / "current_allowed"
            rc = rss.main(
                self._build_argv(
                    output,
                    extra=[
                        "--banana-current-max-A",
                        "2000.0",
                        "--allow-off-spec",
                        "--init-only",
                    ],
                )
            )
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertIs(results["OFF_SPEC_RUN"], True)
            self.assertEqual(
                results["OFF_SPEC_REASONS"],
                ["banana_current_max_above_limit"],
            )

            # Packet WOUT off-spec flag with an on-spec run equilibrium.
            off_packet_bs, off_packet_surface = _copy_packet_with_results_change(
                self.packet,
                root / "offspec_packet",
                lambda payload: (
                    payload.__setitem__("WOUT_CONVENTION", "signed_cw"),
                    payload.__setitem__("WOUT_OFF_SPEC", True),
                ),
            )
            output = root / "packet_refused"
            argv = self._build_argv(
                output,
                extra=[
                    "--equilibrium-path",
                    str(self.positive_wout_path),
                    "--init-only",
                ],
            )
            for index, value in enumerate(argv):
                if value == "--resume-bs-path":
                    argv[index + 1] = str(off_packet_bs)
                if value == "--resume-surface-path":
                    argv[index + 1] = str(off_packet_surface)
            with self.assertRaises(ValueError) as caught:
                rss.main(argv)
            self.assertIn("--allow-off-spec", str(caught.exception))
            self.assertFalse(output.exists())
            output = root / "packet_allowed"
            argv = self._build_argv(
                output,
                extra=[
                    "--equilibrium-path",
                    str(self.positive_wout_path),
                    "--allow-off-spec",
                    "--init-only",
                ],
            )
            for index, value in enumerate(argv):
                if value == "--resume-bs-path":
                    argv[index + 1] = str(off_packet_bs)
                if value == "--resume-surface-path":
                    argv[index + 1] = str(off_packet_surface)
            rc = rss.main(argv)
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertIs(results["OFF_SPEC_RUN"], True)
            self.assertEqual(
                results["OFF_SPEC_REASONS"], ["packet_wout_off_spec"]
            )
            self.assertIs(results["WOUT_OFF_SPEC"], False)

            # Allow flag with no trigger stays on-spec.
            output = root / "on_spec_allowed"
            rc = rss.main(
                self._build_argv(
                    output, extra=["--allow-off-spec", "--init-only"]
                )
            )
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertIs(results["OFF_SPEC_RUN"], False)
            self.assertEqual(results["OFF_SPEC_REASONS"], [])

    def _write_synthetic_sdf_and_agreement(self, directory):
        target = Path(directory)
        manifest = schema.write_synthetic_sdf_export(
            target,
            groups={
                "fixed": schema.SyntheticSdfShape(
                    kind="sphere",
                    center_m=(50.0, 50.0, 50.0),
                    size_m=(1.0, 1.0, 1.0),
                )
            },
            safety_margin_m=0.05,
            error_budget_m=0.01,
        )
        export_sha = schema.sha256_file(manifest)
        agreement = {
            export_sha: {
                "export": "synthetic_export",
                "kind": "sdf",
                "default_required_clearance_m": 0.05,
                "in_loop_minus_cad_m": {"fixed": 0.0},
                "measured_at": "synthetic",
            }
        }
        agreement_path = _write_json_file(target / "agreement.json", agreement)
        return manifest, agreement_path

    def test_sdf_penalty_resume_requires_same_sweep_quadrature(self):
        root = self._temp_dir()
        manifest, _ = self._write_synthetic_sdf_and_agreement(root)
        extra = [
            "--maxiter", "1", "--checkpoint-every", "1",
            "--hardware-keepout-backend", "sdf",
            "--hardware-keepout-sdf-manifest", str(manifest),
        ]
        output = root / "source"
        digest = rss._resume_policy_digest
        legacy_digests = []

        def record_digests(policy):
            current = digest(policy)
            old_keepout = dict(policy["keepout"])
            old_keepout.pop("sweep_quadrature", None)
            legacy_digests.append(digest(dict(policy, keepout=old_keepout)))
            return current

        with mock.patch.object(rss, "_resume_policy_digest", side_effect=record_digests):
            self.assertEqual(rss.main(self._build_argv(output, extra=extra)), 0)
        checkpoint = output / "solver_state_checkpoint.json"
        resume = [*extra, "--resume-solver-checkpoint", str(checkpoint)]
        self.assertEqual(rss.main(self._build_argv(root / "current", extra=resume)), 0)

        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        saved["resume_policy_digest"] = legacy_digests[0]
        _write_json_file(checkpoint, saved)
        with self.assertRaisesRegex(ValueError, "resume_policy_digest"):
            rss.main(self._build_argv(root / "stale", extra=resume))
        self.assertFalse((root / "stale").exists())

    def test_off_spec_sdf_measured_correction_requires_allow_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, agreement_path = self._write_synthetic_sdf_and_agreement(root)
            base_extra = [
                "--hardware-keepout-backend",
                "sdf",
                "--hardware-keepout-sdf-manifest",
                str(manifest),
                "--hardware-keepout-agreement-file",
                str(agreement_path),
                "--hardware-keepout-sdf-clearance-policy",
                "measured_correction",
                "--init-only",
            ]
            output = root / "sdf_refused"
            with self.assertRaises(ValueError) as caught:
                rss.main(self._build_argv(output, extra=base_extra))
            self.assertIn("--allow-off-spec", str(caught.exception))
            self.assertFalse(output.exists())
            output = root / "sdf_allowed"
            rc = rss.main(
                self._build_argv(
                    output, extra=[*base_extra, "--allow-off-spec"]
                )
            )
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertIs(results["OFF_SPEC_RUN"], True)
            self.assertEqual(
                results["OFF_SPEC_REASONS"], ["sdf_measured_correction"]
            )
            self.assertEqual(results["HARDWARE_KEEPOUT_BACKEND"], "sdf")
            self.assertEqual(
                results["HARDWARE_SDF_CLEARANCE_POLICY"], "measured_correction"
            )
            self.assertIn("HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M", results)

    # --- Reporting independence --------------------------------------------------

    def test_reporting_does_not_change_accepted_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequences = {}
            traces = {}
            for label, checkpoint_every in (("without_checkpoints", 0), ("with_checkpoints", 1)):
                records = []
                output = root / label
                with mock.patch.object(
                    rss,
                    "minimize",
                    side_effect=self._deterministic_penalty_minimize(records),
                ):
                    rc = rss.main(
                        self._build_argv(
                            output,
                            extra=[
                                "--maxiter",
                                "2",
                                "--checkpoint-every",
                                str(checkpoint_every),
                            ],
                        )
                    )
                self.assertEqual(rc, 0)
                sequences[label] = [entry.tobytes() for entry in records]
                traces[label] = [
                    json.loads(line)
                    for line in (output / "evaluation_trace.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ]
            self.assertEqual(
                sequences["without_checkpoints"], sequences["with_checkpoints"]
            )
            self.assertEqual(len(sequences["without_checkpoints"]), 2)
            self.assertEqual(
                traces["without_checkpoints"], traces["with_checkpoints"]
            )
            self.assertFalse((root / "without_checkpoints" / "checkpoint_1").exists())
            self.assertTrue((root / "with_checkpoints" / "checkpoint_1").is_dir())
            self.assertTrue((root / "with_checkpoints" / "checkpoint_2").is_dir())

    # --- Step cap ----------------------------------------------------------------

    def test_penalty_step_cap_boxes_and_recentres_trials(self):
        """Each displacement box must follow the latest accepted raw coordinates."""
        initial = np.array([0.0, 0.0], dtype=np.float64)
        target = np.array([0.02, 0.02], dtype=np.float64)
        radius_mm = 0.4
        scaling = rss._build_single_stage_dof_scaling(
            ("x0", "x1"),
            initial,
            np.array([1.0, 1.0]),
            sobolev_alpha=1.0,
            sobolev_power=2,
        )

        class ToySearch:
            def __init__(self):
                self.dof_names = ("x0", "x1")
                self.accepted_x = initial.copy()
                self.accepted_snapshot = None
                self.accepted_J = 0.0
                self.accepted_dJ = np.zeros(2)
                self.problem = SimpleNamespace(
                    restore=lambda snapshot: None, optimizer_bounds=lambda box: list(zip(*box))
                )
                self._last_trial_success = True
                self._last_successful_trial = None

            def term_values(self):
                return {"toy": 0.0}

            def value_and_grad(self, x):
                x_array = np.asarray(x, dtype=np.float64)
                delta = x_array - target
                self._last_trial_success = True
                return 0.5 * float(np.dot(delta, delta)), delta.copy()

        toy = ToySearch()
        trials = []
        accepted_calls = []
        calls = []
        current_call = [0]

        def callback(xk):
            x_array = np.asarray(xk, dtype=np.float64)
            value, gradient = toy.value_and_grad(x_array)
            toy.accepted_x = x_array.copy()
            toy.accepted_J = value
            toy.accepted_dJ = gradient
            accepted_calls.append((current_call[0], x_array.copy()))

        def recording_minimize(fun, x0, **kwargs):
            call_index = len(calls)
            calls.append(
                {
                    "x0": np.asarray(x0, dtype=np.float64).copy(),
                    "bounds": list(kwargs["bounds"]),
                    "options": dict(kwargs["options"]),
                }
            )

            def wrapped(x):
                value, gradient = fun(x)
                trials.append((call_index, np.asarray(x, dtype=np.float64).copy()))
                return value, gradient

            def wrapped_callback(xk):
                previous = current_call[0]
                current_call[0] = call_index
                try:
                    kwargs["callback"](xk)
                finally:
                    current_call[0] = previous

            return scipy_minimize(
                wrapped,
                x0,
                jac=kwargs["jac"],
                method=kwargs["method"],
                bounds=kwargs["bounds"],
                callback=wrapped_callback,
                options=kwargs["options"],
            )

        with mock.patch.object(rss, "minimize", side_effect=recording_minimize):
            result = rss._run_capped_penalty_minimize(
                search=toy,
                x0=initial,
                maxiter=8,
                radius_mm=radius_mm,
                scaling=scaling,
                callback=callback,
                options={"maxiter": 8, "maxcor": 10, "ftol": 1e-15, "gtol": 1e-15},
            )
        self.assertGreater(len(calls), 1, "the capped solve must re-centre")
        self.assertGreater(len({tuple(call["x0"]) for call in calls}), 1)
        self.assertTrue(np.array_equal(calls[0]["x0"], initial))
        self.assertEqual(
            len({tuple(call["x0"]) for call in calls}),
            len(calls),
            "each chunk re-centres on the previous chunk's accepted end point",
        )
        self.assertEqual(result.nit, sum(chunk["iterations"] for chunk in toy._step_cap_chunks))
        self.assertLess(toy.accepted_J, 0.5 * float(np.dot(initial - target, initial - target)))
        for call_index, raw_trial in trials:
            bounds = calls[call_index]["bounds"]
            for coordinate, (lower, upper) in zip(raw_trial, bounds):
                self.assertGreaterEqual(coordinate, lower - 1.0e-12)
                self.assertLessEqual(coordinate, upper + 1.0e-12)
        self.assertEqual(len(accepted_calls), len(calls))
        for call_index, accepted_x in accepted_calls:
            self.assertGreaterEqual(call_index, 0)
            bounds = calls[call_index]["bounds"]
            for coordinate, (lower, upper) in zip(accepted_x, bounds):
                self.assertGreaterEqual(coordinate, lower)
                self.assertLessEqual(coordinate, upper)
        for call in calls:
            self.assertEqual(call["options"]["maxiter"], 1)
            self.assertEqual(len(call["bounds"]), 2)
            expected_lower = call["x0"] - radius_mm * scaling.scale
            expected_upper = call["x0"] + radius_mm * scaling.scale
            for index, (lower, upper) in enumerate(call["bounds"]):
                self.assertAlmostEqual(lower, expected_lower[index])
                self.assertAlmostEqual(upper, expected_upper[index])

    def test_penalty_step_cap_real_scipy_keeps_accepted_trials_in_box(self):
        radius_mm = 0.01
        chunks = []
        recorded_scaling = {}
        original_scaling = rss._build_problem_dof_scaling

        def scaling_wrapper(problem, x):
            scaling = original_scaling(problem, x)
            recorded_scaling["scale"] = np.asarray(
                scaling.scale, dtype=np.float64
            ).copy()
            return scaling

        def recording_minimize(fun, x0, **kwargs):
            bounds = list(kwargs["bounds"])
            accepted = []

            def callback(xk):
                accepted.append(np.asarray(xk, dtype=np.float64).copy())
                kwargs["callback"](xk)

            result = scipy_minimize(
                fun,
                x0,
                jac=kwargs["jac"],
                method=kwargs["method"],
                bounds=kwargs["bounds"],
                callback=callback,
                options=kwargs["options"],
            )
            chunks.append(
                {
                    "x0": np.asarray(x0, dtype=np.float64).copy(),
                    "bounds": bounds,
                    "accepted": accepted,
                    "nit": int(result.nit),
                }
            )
            return result

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capped_real"
            with (
                mock.patch.object(
                    rss, "minimize", side_effect=recording_minimize
                ),
                mock.patch.object(
                    rss,
                    "_build_problem_dof_scaling",
                    side_effect=scaling_wrapper,
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--maxiter",
                            "3",
                            "--penalty-max-step-displacement-mm",
                            repr(radius_mm),
                            "--hardware-search-mode",
                            "warn",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            scale = recorded_scaling["scale"]
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertGreaterEqual(results["SEARCH_STEP_IT"], 2)
            accepted = [
                (entry["bounds"], x)
                for entry in chunks
                for x in entry["accepted"]
            ]
            self.assertGreaterEqual(len(accepted), 2)
            for entry in chunks:
                expected_lower = entry["x0"] - radius_mm * scale
                expected_upper = entry["x0"] + radius_mm * scale
                for index, (lower, upper) in enumerate(entry["bounds"]):
                    self.assertAlmostEqual(lower, expected_lower[index])
                    self.assertAlmostEqual(upper, expected_upper[index])
            for bounds, accepted_x in accepted:
                for coordinate, (lower, upper) in zip(accepted_x, bounds):
                    self.assertGreaterEqual(coordinate, lower)
                    self.assertLessEqual(coordinate, upper)
            self.assertEqual(len(chunks), len(results["PENALTY_STEP_CAP"]["chunks"]))

    def test_penalty_maxiter_zero_and_all_surface_solves_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            zero_output = root / "maxiter_zero"
            rc = rss.main(
                self._build_argv(zero_output, extra=["--maxiter", "0"])
            )
            self.assertEqual(rc, 0)
            zero_results = json.loads(
                (zero_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(zero_results["OPTIMIZER_SUCCESS"], False)
            self.assertEqual(zero_results["TERMINATION_MESSAGE"], "maxiter_zero")
            self.assertEqual(zero_results["SEARCH_STEP_IT"], 0)
            self.assertEqual(
                zero_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"], 0
            )
            self.assertEqual(
                (zero_output / "evaluation_trace.jsonl").read_text(
                    encoding="utf-8"
                ),
                "",
            )
            self.assertTrue(
                (zero_output / "final_packet" / "biot_savart_opt.json").is_file()
            )
            self.assertTrue((zero_output / "solver_state_checkpoint.json").is_file())

            failed_output = root / "failed_solves"
            original_build = sso.build_single_stage_problem

            def build_then_fail(*args, **kwargs):
                built = original_build(*args, **kwargs)
                real_solve = built._solve
                calls = [0]

                def fail_after_setup():
                    calls[0] += 1
                    if calls[0] == 1:
                        return real_solve()
                    return sso.SurfaceSolveReport(
                        False, 0, math.nan, False, 0, 0, {}
                    )

                built._solve = fail_after_setup
                return built

            with mock.patch.object(
                sso,
                "build_single_stage_problem",
                side_effect=build_then_fail,
            ):
                rc = rss.main(
                    self._build_argv(
                        failed_output, extra=["--maxiter", "1"]
                    )
                )
            self.assertEqual(rc, 0)
            failed_results = json.loads(
                (failed_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(failed_results["OPTIMIZER_SUCCESS"], False)
            self.assertIn(
                "surface_solve_failed", failed_results["TERMINATION_MESSAGE"]
            )
            self.assertEqual(failed_results["SEARCH_STEP_IT"], 0)
            self.assertGreater(
                failed_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"], 0
            )
            self.assertEqual(
                failed_results["SEARCH_STEP_SURFACE_SOLVE_FAILURES"],
                failed_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"],
            )
            self.assertEqual(
                failed_results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"],
                failed_results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"],
            )
            lines = [
                json.loads(line)
                for line in (failed_output / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertGreater(len(lines), 0)
            for line in lines:
                self.assertIs(line["accepted"], False)
                self.assertEqual(line["rejection_reason"], "surface_solve")
                self.assertIs(line["surface_solve_success"], False)
            checkpoint = json.loads(
                (failed_output / "solver_state_checkpoint.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(checkpoint["accepted_iterations"], 0)
            self.assertEqual(
                checkpoint["accepted_incumbent"]["x"],
                [float(value) for value in self.baseline_x],
            )
            self.assertTrue((failed_output / "results.json").is_file())
            self.assertTrue((failed_output / "final_packet").is_dir())

    def test_penalty_finalize_does_not_resolve_surface_or_write_row_values(self):
        captured = {}
        original_build = sso.build_single_stage_problem

        def build_wrapper(*args, **kwargs):
            problem = original_build(*args, **kwargs)
            captured["problem"] = problem
            captured["calls"] = []
            real_value_and_grad = problem.value_and_grad

            def counting_value_and_grad(*call_args, **call_kwargs):
                captured["calls"].append(
                    (
                        np.array(call_args[0], dtype=np.float64, copy=True),
                        bool(call_kwargs.get("with_hard_rows", False)),
                    )
                )
                return real_value_and_grad(*call_args, **call_kwargs)

            problem.value_and_grad = counting_value_and_grad
            return problem

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            zero_output = root / "maxiter_zero"
            with mock.patch.object(
                sso,
                "build_single_stage_problem",
                side_effect=build_wrapper,
            ):
                rc = rss.main(
                    self._build_argv(
                        zero_output, extra=["--maxiter", "0"]
                    )
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(captured["calls"]), 1)
            self.assertIs(captured["calls"][0][1], True)
            zero_results = json.loads(
                (zero_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(zero_results["HARDWARE_CONSTRAINTS_OK"], True)
            self.assertIs(zero_results["FINAL_FEASIBILITY_OK"], True)
            self.assertEqual(zero_results["SEARCH_STEP_IT"], 0)

            feasible_output = root / "feasible"
            records = []
            with mock.patch.object(
                rss,
                "minimize",
                side_effect=self._deterministic_penalty_minimize(records),
            ):
                rc = rss.main(
                    self._build_argv(
                        feasible_output, extra=["--maxiter", "1"]
                    )
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(records), 1)
            summary_path = (
                feasible_output / "best_feasible" / "best_feasible_results.json"
            )
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertNotIn("row_values", summary)
            self.assertIn("hard_row_values", summary)
            self.assertEqual(
                set(summary["hard_row_values"]),
                set(self.problem.alm_row_names()),
            )
            self.assertIs(summary["hard_feasible"], True)

    def test_penalty_invalid_accept_status_99_maps_to_explicit_failure(self):
        def bad_minimize(
            fun,
            x0,
            *,
            jac,
            method,
            bounds=None,
            callback=None,
            options=None,
        ):
            del jac, method, bounds, options
            search = fun.__self__

            def bad_callback(xk):
                callback(xk)

            try:
                bad_callback(np.asarray(x0, dtype=np.float64).copy())
            except StopIteration as error:
                return SimpleNamespace(
                    x=search.accepted_x.copy(),
                    fun=search.accepted_J,
                    nit=0,
                    success=False,
                    status=99,
                    message=str(error),
                )
            raise AssertionError("callback did not raise StopIteration")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid_accept"
            with mock.patch.object(
                rss, "minimize", side_effect=bad_minimize
            ):
                rc = rss.main(
                    self._build_argv(output, extra=["--maxiter", "1"])
                )
            self.assertEqual(rc, 0)
            results = json.loads(
                (output / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(results["OPTIMIZER_SUCCESS"], False)
            self.assertTrue(
                results["TERMINATION_MESSAGE"].startswith(
                    "optimizer_invalid_accept"
                )
            )
            self.assertEqual(results["OPTIMIZER_INVALID_ACCEPTS_TOTAL"], 1)
            self.assertEqual(results["INVALID_STATE_REJECTS_TOTAL"], 1)
            self.assertEqual(results["SEARCH_STEP_IT"], 0)

    def test_optimizer_invalid_accept_counter_and_explicit_failure(self):
        trial = self.baseline_x.copy()
        trial[0] += 0.001
        problem = self.problem
        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(directory)
        hard_rows = _all_negative_row_values(problem)[2]
        with mock.patch.object(
            problem, "_hard_row_values", return_value=hard_rows
        ):
            value, gradient = search.value_and_grad(trial)
            self.assertEqual(value, search.problem.last_evaluation().value)
            self.assertEqual(
                gradient.tobytes(), search.problem.last_evaluation().grad.tobytes()
            )
            wrong_x = self.baseline_x.copy()
            wrong_x[1] += 0.123
            with self.assertRaises(StopIteration) as caught:
                search.accept_callback(wrong_x)
        self.assertIn("not the last successful trial", str(caught.exception))
        self.assertEqual(counters["optimizer_invalid_accepts_total"], 1)
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self.assertEqual(counters["accepted_iterations"], 0)
        self._assert_state_restored(accepted_snapshot)

    def test_accept_callback_before_successful_trial_is_invalid(self):
        directory = self._temp_dir()
        search, counters, trace, accepted_snapshot = self._new_search(directory)
        with self.assertRaises(StopIteration) as caught:
            search.accept_callback(self.baseline_x)
        self.assertIn("before any successful trial", str(caught.exception))
        self.assertEqual(counters["optimizer_invalid_accepts_total"], 1)
        self.assertEqual(counters["invalid_state_rejects_total"], 1)
        self.assertEqual(counters["accepted_iterations"], 0)
        self._assert_state_restored(accepted_snapshot)

    def test_deterministic_results_json_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = []
            for label in ("first", "second"):
                records = []
                output = root / label
                with mock.patch.object(
                    rss,
                    "minimize",
                    side_effect=self._deterministic_penalty_minimize(records),
                ):
                    rc = rss.main(
                        self._build_argv(
                            output, extra=["--maxiter", "1"]
                        )
                    )
                self.assertEqual(rc, 0)
                outputs.append(output)
            first_bytes = (outputs[0] / "results.json").read_bytes()
            second_bytes = (outputs[1] / "results.json").read_bytes()
            self.assertEqual(first_bytes, second_bytes)
            self._assert_no_absolute_paths(
                json.loads(first_bytes.decode("utf-8"))
            )

    # --- Chain smoke -------------------------------------------------------------

    def test_chain_smoke_init_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            init_output = root / "init_only"
            start = time.perf_counter()
            rc = rss.main(
                self._build_argv(init_output, extra=["--init-only"])
            )
            init_seconds = time.perf_counter() - start
            self.assertLess(init_seconds, 30.0)
            self.assertEqual(rc, 0)
            init_results = json.loads(
                (init_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(init_results["INIT_ONLY"], True)
            self.assertTrue((init_output / "results.json").is_file())
            self.assertFalse((init_output / "final_packet").exists())

    def test_chain_smoke_five_penalty_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_output = root / "five_steps"
            start = time.perf_counter()
            rc = rss.main(
                self._build_argv(
                    run_output,
                    extra=[
                        "--maxiter",
                        "5",
                        "--hardware-search-mode",
                        "warn",
                        "--single-stage-qs-weight",
                        "1.0",
                        "--penalty-max-step-displacement-mm",
                        "20.0",
                    ],
                )
            )
            run_seconds = time.perf_counter() - start
            self.assertLess(run_seconds, 30.0)
            self.assertEqual(rc, 0)
            results = json.loads(
                (run_output / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(results["INIT_ONLY"], False)
            self.assertTrue((run_output / "biot_savart_opt.json").is_file())
            self.assertTrue(
                (run_output / "final_packet" / "biot_savart_opt.json").is_file()
            )
            self.assertGreaterEqual(results["SEARCH_STEP_SURFACE_SOLVE_ATTEMPTS"], 5)
            self.assertEqual(results["SEARCH_STEP_IT"], 5)

    def test_chain_smoke_point_cloud_backend_two_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corner_reach = math.hypot(
                self.spec_values["channel_width_binormal_m"] / 2.0,
                self.spec_values["channel_depth_normal_m"] / 2.0,
            )
            points = np.array(
                [
                    [20.0, 20.0, 20.0],
                    [21.0, 20.0, 20.0],
                    [20.0, 21.0, 20.0],
                    [20.0, 20.0, 21.0],
                ]
            )
            cloud_path = schema.write_synthetic_point_cloud_export(
                root,
                groups={"fixed": points},
                recorded_min_distance_m=corner_reach + 0.05,
            )
            output = root / "point_cloud_run"
            start = time.perf_counter()
            rc = rss.main(
                self._build_argv(
                    output,
                    extra=[
                        "--maxiter",
                        "2",
                        "--hardware-keepout-backend",
                        "point_cloud",
                        "--hardware-keepout-json",
                        str(cloud_path),
                        "--single-stage-qs-weight",
                        "1.0",
                    ],
                )
            )
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 60.0)
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["HARDWARE_KEEPOUT_BACKEND"], "point_cloud")
            self.assertIn("HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M", results)
            self.assertIn(
                "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M", results
            )
            self.assertEqual(results["SEARCH_STEP_IT"], 2)

    def test_chain_smoke_sdf_backend_two_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, agreement_path = self._write_synthetic_sdf_and_agreement(root)
            output = root / "sdf_run"
            start = time.perf_counter()
            rc = rss.main(
                self._build_argv(
                    output,
                    extra=[
                        "--maxiter",
                        "2",
                        "--allow-off-spec",
                        "--single-stage-qs-weight",
                        "1.0",
                        "--hardware-keepout-backend",
                        "sdf",
                        "--hardware-keepout-sdf-manifest",
                        str(manifest),
                        "--hardware-keepout-agreement-file",
                        str(agreement_path),
                        "--hardware-keepout-sdf-clearance-policy",
                        "measured_correction",
                    ],
                )
            )
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 60.0, f"sdf smoke took {elapsed:.1f} s")
            self.assertEqual(rc, 0)
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["HARDWARE_KEEPOUT_BACKEND"], "sdf")
            self.assertIs(results["OFF_SPEC_RUN"], True)
            self.assertIn(
                "sdf_measured_correction", results["OFF_SPEC_REASONS"]
            )
            self.assertEqual(results["SEARCH_STEP_IT"], 2)

    # --- Valid-input contract ----------------------------------------------------

    def test_valid_input_contract_rejects_invalid_dof_vectors_before_state_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            search, counters, trace, accepted_snapshot = self._new_search(directory)
            valid_length = len(self.baseline_x)
            invalid_values = [
                np.zeros(valid_length, dtype=complex),
                np.array([True] * valid_length),
                np.array([None] * valid_length, dtype=object),
                np.array(["1.0"] * valid_length),
                np.ones((valid_length, 1)),
                np.zeros(0),
                np.zeros(valid_length + 1),
                np.full(valid_length, math.nan),
                np.full(valid_length, math.inf),
            ]
            for value in invalid_values:
                with self.subTest(dtype=np.asarray(value).dtype, shape=np.shape(value)):
                    with self.assertRaises(ValueError):
                        search.value_and_grad(value)
                    self._assert_state_restored(accepted_snapshot)
                    self.assertEqual(trace.next_index, 0)
                    self.assertEqual(counters["surface_solve_attempts"], 0)
            self.assertEqual(self._read_trace(trace), [])

    def test_valid_input_contract_numeric_ranges_and_weights(self):
        cases = [
            ["--constraint-weight", "nan"],
            ["--vol-target", "inf"],
            ["--iotas-weight", "inf"],
            ["--res-weight", "-1.0"],
            ["--cc-dist", "1e-13"],
            ["--curvature-threshold", "2e6"],
            ["--alm-distance-smoothing", "2e6"],
            ["--nphi", "7"],
            ["--ntheta", "4097"],
            ["--mpol", "0"],
            ["--ntor", "65"],
            ["--curvature-p-norm", "0"],
            ["--single-stage-width-min-threshold", "nan"],
            ["--banana-current-max-A", "0.0"],
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                output = self._temp_dir() / "invalid"
                with self.assertRaises(ValueError) as caught:
                    rss.main(self._build_argv(output, extra=extra))
                self.assertIn(extra[0], str(caught.exception))
                self.assertFalse(output.exists())

    def test_valid_input_contract_rejects_bool_for_int_and_nonfinite_penalty_cap(self):
        args = self.parser.parse_args(self._build_argv(self._temp_dir() / "unused"))
        args.maxiter = True
        with self.assertRaises(ValueError) as caught:
            rss._validate_driver_flags(args)
        self.assertIn("--maxiter", str(caught.exception))
        args = self.parser.parse_args(
            self._build_argv(
                self._temp_dir() / "unused",
                extra=["--penalty-max-step-displacement-mm", "nan"],
            )
        )
        output = self._temp_dir() / "invalid_cap"
        args.output_root = output
        with self.assertRaises(ValueError) as caught:
            rss._prepare_run(args)
        self.assertIn("--penalty-max-step-displacement-mm", str(caught.exception))
        self.assertIn("nan", str(caught.exception))
        self.assertFalse(output.exists())

    def test_valid_input_contract_paths_and_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing_file = root / "missing_file"
            directory_path = root / "a_directory"
            directory_path.mkdir()
            cases = [
                (
                    "--equilibrium-path",
                    missing_file,
                ),
                (
                    "--equilibrium-path",
                    directory_path,
                ),
                (
                    "--resume-bs-path",
                    missing_file,
                ),
                (
                    "--resume-surface-path",
                    missing_file,
                ),
                (
                    "--device-spec",
                    missing_file,
                ),
                (
                    "--resume-solver-checkpoint",
                    missing_file,
                ),
                (
                    "--hardware-keepout-backend",
                    "point_cloud",
                ),
            ]
            for flag, value in cases:
                with self.subTest(flag=flag, value=str(value)):
                    output = root / "output_refused"
                    argv = self._build_argv(output)
                    if flag == "--equilibrium-path":
                        for index, item in enumerate(argv):
                            if item == flag:
                                argv[index + 1] = str(value)
                    elif flag == "--resume-bs-path":
                        for index, item in enumerate(argv):
                            if item == flag:
                                argv[index + 1] = str(value)
                    elif flag == "--resume-surface-path":
                        for index, item in enumerate(argv):
                            if item == flag:
                                argv[index + 1] = str(value)
                    elif flag == "--device-spec":
                        for index, item in enumerate(argv):
                            if item == flag:
                                argv[index + 1] = str(value)
                    else:
                        argv.extend([flag, str(value)])
                    with self.assertRaises(ValueError):
                        rss.main(argv)
                    self.assertFalse(output.exists())

            # Empty coil groups are rejected by the schema/geometry validation.
            empty_packet_bs, empty_packet_surface = _copy_packet_with_results_change(
                self.packet,
                root / "empty_packet",
                lambda payload: payload["COIL_GROUPS"][0].__setitem__("count", 0),
            )
            output = root / "empty_refused"
            argv = self._build_argv(output)
            for index, item in enumerate(argv):
                if item == "--resume-bs-path":
                    argv[index + 1] = str(empty_packet_bs)
                if item == "--resume-surface-path":
                    argv[index + 1] = str(empty_packet_surface)
            with self.assertRaises(ValueError):
                rss.main(argv)
            self.assertFalse(output.exists())

    def test_valid_input_contract_sha256_checkpoint_field(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_output = root / "source"

            def quick_minimize(fun, x0, *, jac, method, bounds=None, callback=None, options=None):
                del x0, jac, method, bounds, options
                search = fun.__self__
                trial = search.accepted_x.copy()
                trial[0] += 1.0e-5
                fun(trial)
                callback(trial)
                return SimpleNamespace(
                    x=search.accepted_x.copy(),
                    fun=search.accepted_J,
                    nit=1,
                    success=True,
                    status=0,
                    message="quick",
                )

            with mock.patch.object(rss, "minimize", side_effect=quick_minimize):
                rc = rss.main(
                    self._build_argv(
                        source_output,
                        extra=["--maxiter", "1", "--checkpoint-every", "1"],
                    )
                )
            self.assertEqual(rc, 0)
            checkpoint = json.loads(
                (source_output / "solver_state_checkpoint.json").read_text(
                    encoding="utf-8"
                )
            )
            checkpoint["resume_packet_identity"]["bs_sha256"] = "ABCDEF"
            mutated_path = root / "mutated_checkpoint.json"
            mutated_path.write_text(
                json.dumps(checkpoint, indent=2, sort_keys=True), encoding="utf-8"
            )
            output = root / "sha_refused"
            with self.assertRaises(ValueError) as caught:
                rss.main(
                    self._build_argv(
                        output,
                        extra=[
                            "--resume-solver-checkpoint",
                            str(mutated_path),
                        ],
                    )
                )
            self.assertIn("bs_sha256", str(caught.exception))
            self.assertFalse(output.exists())

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_hard_mode_rejects_lcfs_violation_and_honors_curvature_rel_tol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Construct a clean feasible hard_map matching all required groups + lcfs rows.
            base_hard = {
                "coil_coil_spacing": -0.2,
                "coil_surface_spacing": -0.2,
                "max_curvature": -0.2,
                "coil_length_upper_bound": -0.2,
                "coil_length_min": -0.2,
                "poloidal_extent": -0.2,
                "width_min": -0.2,
                "width_max": -0.2,
                "self_intersect": -0.2,
                "banana_current_upper_bound": -0.2,
                "lcfs_minor_radius": -0.1,
                "lcfs_major_radius": -0.1,
            }
            thresholds = {"max_curvature": 20.0}
            alm_rows = tuple(base_hard.keys())
            self.assertTrue(rss._alm_search_hardware_ok(base_hard, thresholds, alm_rows))
            # F1a: LCFS-only violation fails ALM search hardware check while core _hard_row_checks ignores it.
            lcfs_bad = dict(base_hard, lcfs_major_radius=0.1)
            self.assertFalse(rss._alm_search_hardware_ok(lcfs_bad, thresholds, alm_rows))
            self.assertTrue(rss._hard_row_checks(lcfs_bad)[2])
            # F1b: max_curvature within 1e-6 relative tolerance is accepted; above is rejected.
            curv_within = dict(base_hard, max_curvature=0.5e-6 * 20.0)
            curv_over = dict(base_hard, max_curvature=2.0e-6 * 20.0)
            self.assertTrue(rss._alm_search_hardware_ok(curv_within, thresholds, alm_rows))
            self.assertFalse(rss._alm_search_hardware_ok(curv_over, thresholds, alm_rows))

            # End-to-end driver check: ALM trial with only lcfs_major_radius > 0 rejected under hard, accepted under warn.
            for mode, expect_reject in (("hard", True), ("warn", False)):
                with self.subTest(mode=mode):
                    out_dir = root / f"lcfs_{mode}"
                    captured = {}

                    def fake_run_alm(alm_problem, controls, *, callbacks=None, resume=None):
                        del controls, callbacks, resume
                        x0 = np.array(alm_problem.x0, dtype=np.float64)
                        raw0 = alm_problem.evaluate(x0)
                        captured["raw0"] = raw0
                        return SimpleNamespace(
                            x=x0,
                            success=True,
                            converged_to_tolerances=True,
                            termination_reason="converged",
                            solver_termination_reason="converged",
                            unusable_evaluations=0,
                            usable_evaluations_away_from_x0=0,
                            outer_iterations=0,
                            total_inner_iterations=0,
                            multipliers=np.zeros(len(alm_problem.row_names)),
                            penalty=1.0,
                            restored_best_feasible=False,
                            best_feasible_x=None,
                            history=(),
                            results_fields=lambda: {},
                        )

                    orig_eval_raw = sso.SingleStageProblem.evaluate_alm_raw

                    def patched_eval_raw(problem_self, x, *, reject_solved=None):
                        raw = orig_eval_raw(problem_self, x, reject_solved=reject_solved)
                        hard = np.full(len(raw.row_names), -0.2, dtype=np.float64)
                        idx = raw.row_names.index("lcfs_major_radius")
                        hard[idx] = 0.1
                        return dataclasses.replace(raw, hard_values=hard)

                    with (
                        mock.patch.object(alm_adapter, "run_alm", side_effect=fake_run_alm),
                        mock.patch.object(
                            sso.SingleStageProblem,
                            "evaluate_alm_raw",
                            new=patched_eval_raw,
                        ),
                    ):
                        rss.main(
                            self._build_argv(
                                out_dir,
                                extra=[
                                    "--constraint-method",
                                    "alm",
                                    "--length-weight",
                                    "0",
                                    "--hardware-search-mode",
                                    mode,
                                    "--alm-max-outer-iters",
                                    "1",
                                ],
                            )
                        )
                    self.assertIs(captured["raw0"].rejected, expect_reject)
                    if expect_reject:
                        self.assertEqual(captured["raw0"].diagnostics["rejected_reason"], "hardware")
                        self.assertIsNotNone(captured["raw0"].rejection_barrier_factor)
                        self.assertGreaterEqual(captured["raw0"].rejection_barrier_factor, 1.0)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_nonfinite_objective_after_successful_solve_maps_to_nonfinite_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "nonfinite_alm"
            captured = {}

            def fake_run_alm(alm_problem, controls, *, callbacks=None, resume=None):
                del controls, callbacks, resume
                x0 = np.array(alm_problem.x0, dtype=np.float64)
                trial = x0.copy()
                trial[0] += 1.0e-4
                captured["raw_trial"] = alm_problem.evaluate(trial)
                return SimpleNamespace(
                    x=x0,
                    success=True,
                    converged_to_tolerances=True,
                    termination_reason="converged",
                    solver_termination_reason="converged",
                    unusable_evaluations=1,
                    usable_evaluations_away_from_x0=0,
                    outer_iterations=0,
                    total_inner_iterations=0,
                    multipliers=np.zeros(len(alm_problem.row_names)),
                    penalty=1.0,
                    restored_best_feasible=False,
                    best_feasible_x=None,
                    history=(),
                    results_fields=lambda: {},
                )

            orig_private_eval = sso.SingleStageProblem._evaluate

            def nan_value_on_alm_trial(problem_self, x, **kwargs):
                res = orig_private_eval(problem_self, x, **kwargs)
                if kwargs.get("with_rows") and res is not None:
                    return dataclasses.replace(res, value=float("nan"))
                return res

            with (
                mock.patch.object(alm_adapter, "run_alm", side_effect=fake_run_alm),
                mock.patch.object(
                    sso.SingleStageProblem,
                    "_evaluate",
                    new=nan_value_on_alm_trial,
                ),
            ):
                rc = rss.main(
                    self._build_argv(
                        out_dir,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--hardware-search-mode",
                            "warn",
                            "--alm-max-outer-iters",
                            "1",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            self.assertTrue(captured["raw_trial"].rejected)
            self.assertEqual(
                captured["raw_trial"].diagnostics["rejected_reason"],
                "nonfinite_evaluation",
            )
            self.assertIsNone(captured["raw_trial"].rejection_barrier_factor)
            results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], 1)
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"], 0)
            trace_lines = [
                json.loads(line)
                for line in (out_dir / "evaluation_trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(trace_lines[-1]["rejection_reason"], "nonfinite_evaluation")

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_restore_state_reanchors_search_accepted_x_and_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "restore_reanchor"
            observed = {}

            def fake_run_alm(alm_problem, controls, *, callbacks=None, resume=None):
                del controls, resume
                x0 = np.array(alm_problem.x0, dtype=np.float64)
                raw0 = alm_problem.evaluate(x0)
                self.assertFalse(raw0.rejected)
                incumbent_snapshot = alm_problem.snapshot_state()
                x1 = x0.copy()
                x1[0] += 1.0e-4
                raw1 = alm_problem.evaluate(x1)
                self.assertFalse(raw1.rejected)
                terms1 = alm_adapter.augmented_terms(
                    raw1, "single_stage", np.zeros(len(raw1.row_names)), 1.0
                )
                callbacks.on_accepted(x1, terms1)
                # Search accepted state is now at x1; restore incumbent at x0.
                alm_problem.restore_state(incumbent_snapshot)
                # Inspect the search step via the next evaluate call's restored snapshot.
                restore_calls = []
                orig_restore = sso.SingleStageProblem.restore

                def spy_restore(prob_self, snap):
                    restore_calls.append(snap)
                    return orig_restore(prob_self, snap)

                with mock.patch.object(
                    sso.SingleStageProblem,
                    "restore",
                    new=spy_restore,
                ):
                    alm_problem.evaluate(x0)
                observed["first_restore_on_eval"] = restore_calls[0]
                observed["incumbent_snapshot"] = incumbent_snapshot
                return SimpleNamespace(
                    x=x0,
                    success=True,
                    converged_to_tolerances=True,
                    termination_reason="restored_best_feasible",
                    solver_termination_reason="restored_best_feasible",
                    unusable_evaluations=0,
                    usable_evaluations_away_from_x0=1,
                    outer_iterations=1,
                    total_inner_iterations=1,
                    multipliers=np.zeros(len(alm_problem.row_names)),
                    penalty=1.0,
                    restored_best_feasible=True,
                    best_feasible_x=x0,
                    history=(),
                    results_fields=lambda: {},
                )

            with mock.patch.object(alm_adapter, "run_alm", side_effect=fake_run_alm):
                rc = rss.main(
                    self._build_argv(
                        out_dir,
                        extra=[
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0",
                            "--hardware-search-mode",
                            "warn",
                            "--alm-max-outer-iters",
                            "1",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            self.assertIs(
                observed["first_restore_on_eval"], observed["incumbent_snapshot"]
            )

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_refused_alm_resume_preserves_evaluation_trace(self):
        """Blocker 1: refused ALM resumes from a genuinely resumable checkpoint never truncate trace."""
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "alm_refuse"
            base_extra = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0",
                "--hardware-search-mode",
                "warn",
                "--alm-max-outer-iters",
                "4",
                "--alm-inner-chunk-maxiter",
                "1",
                "--maxiter",
                "20",
                "--curvature-threshold",
                "8.0",
            ]
            original_write = alm_adapter.write_alm_partial_state
            calls = {"count": 0}

            def stop_after_resumable_boundary(out_path, checkpoint):
                path = original_write(out_path, checkpoint)
                calls["count"] += 1
                if calls["count"] == 2:
                    raise OSError("stop at resumable boundary 1")
                return path

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_after_resumable_boundary
            ):
                with self.assertRaises(OSError):
                    rss.main(self._build_argv(out_dir, extra=base_extra))
            trace_path = out_dir / "evaluation_trace.jsonl"
            checkpoint_path = out_dir / "solver_state_checkpoint.json"
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertIs(ckpt["alm"]["resume_policy"]["resume_eligible"], True)
            self.assertIsNone(ckpt["alm"]["resume_policy"]["termination_reason"])
            # Append a distinct trailing sentinel line to prove refusal never truncates trace.
            original_lines = trace_path.read_text(encoding="utf-8").splitlines()
            extra_entry = json.loads(original_lines[-1])
            extra_entry["index"] = len(original_lines)
            extra_entry["sentinel"] = "must_survive_refused_resume"
            trace_path.write_text(
                "\n".join(original_lines + [json.dumps(extra_entry)]) + "\n",
                encoding="utf-8",
            )
            before_bytes = trace_path.read_bytes()
            bad_mutations = [
                ("terminal", lambda c: c["alm"]["resume_policy"].__setitem__("resume_eligible", False)),
                (
                    "completed_outer_iterations",
                    lambda c: c["alm"]["resume_policy"].__setitem__("completed_outer_iterations", 99),
                ),
                (
                    "penalty_max",
                    lambda c: (
                        c["alm"].__setitem__("penalty", 1.0e30),
                        c["alm"]["history"][-1].__setitem__("penalty", 1.0e30),
                    ),
                ),
                (
                    "multiplier_max",
                    lambda c: c["alm"].__setitem__(
                        "multipliers", [1.0e30] * len(c["alm"]["multipliers"])
                    ),
                ),
                ("boolean", lambda c: c["accepted_incumbent"]["x"].__setitem__(0, True)),
                (
                    "runaway",
                    lambda c: c["accepted_incumbent"]["x"].__setitem__(
                        0, float(c["accepted_incumbent"]["x"][0]) + 11.0
                    ),
                ),
            ]
            for expected_pattern, mutate in bad_mutations:
                with self.subTest(case=expected_pattern):
                    bad_ckpt = copy.deepcopy(ckpt)
                    mutate(bad_ckpt)
                    checkpoint_path.write_text(json.dumps(bad_ckpt, indent=2), encoding="utf-8")
                    (out_dir / "alm_state.partial.json").write_text(
                        json.dumps(bad_ckpt["alm"], indent=2), encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ValueError, expected_pattern):
                        rss.main(
                            self._build_argv(
                                out_dir,
                                extra=base_extra
                                + ["--resume-solver-checkpoint", str(checkpoint_path)],
                            )
                        )
                    self.assertEqual(trace_path.read_bytes(), before_bytes)

            # 7th refusal case: under --hardware-search-mode hard, shifting both
            # alm.x and accepted_incumbent.x identically (zero distance) to a
            # high-curvature state must refuse during preflight BEFORE opening trace.
            hard_dir = Path(directory) / "alm_refuse_hard_policy"
            hard_extra = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0",
                "--hardware-search-mode",
                "hard",
                "--alm-max-outer-iters",
                "4",
                "--alm-inner-chunk-maxiter",
                "1",
                "--maxiter",
                "20",
                "--curvature-threshold",
                "15.0",
                "--single-stage-qs-weight",
                "1.0",
            ]
            hard_calls = {"count": 0}

            def stop_hard_boundary(out_path, checkpoint):
                path = original_write(out_path, checkpoint)
                hard_calls["count"] += 1
                if hard_calls["count"] == 2:
                    raise OSError("stop hard run at resumable boundary 1")
                return path

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_hard_boundary
            ):
                with self.assertRaises(OSError):
                    rss.main(self._build_argv(hard_dir, extra=hard_extra))
            hard_trace_path = hard_dir / "evaluation_trace.jsonl"
            hard_ckpt_path = hard_dir / "solver_state_checkpoint.json"
            hard_ckpt = json.loads(hard_ckpt_path.read_text(encoding="utf-8"))
            self.assertIs(hard_ckpt["alm"]["resume_policy"]["resume_eligible"], True)
            self.assertIsNone(hard_ckpt["alm"]["resume_policy"]["termination_reason"])
            hard_lines = hard_trace_path.read_text(encoding="utf-8").splitlines()
            hard_sentinel = json.loads(hard_lines[-1])
            hard_sentinel["index"] = len(hard_lines)
            hard_sentinel["sentinel"] = "must_survive_hard_policy_refusal"
            hard_trace_path.write_text(
                "\n".join(hard_lines + [json.dumps(hard_sentinel)]) + "\n",
                encoding="utf-8",
            )
            hard_before_bytes = hard_trace_path.read_bytes()
            with self.subTest(case="hardware_search_policy"):
                bad_hard_ckpt = copy.deepcopy(hard_ckpt)
                bad_hard_ckpt["alm"]["x"][8] = 0.135
                bad_hard_ckpt["accepted_incumbent"]["x"][8] = 0.135
                hard_probe_prep = rss._prepare_run(
                    rss.build_parser().parse_args(
                        self._build_argv(hard_dir / "_probe_sdm", extra=hard_extra)
                    )
                )
                hard_probe_prob = sso.build_single_stage_problem(
                    hard_probe_prep.packet,
                    hard_probe_prep.args.equilibrium_path,
                    hard_probe_prep.settings,
                )
                hard_probe_raw = hard_probe_prob.evaluate_alm_raw(
                    np.asarray(bad_hard_ckpt["alm"]["x"], dtype=np.float64)
                )
                hard_probe_res = constraint_table.resolve_rows(
                    "single_stage",
                    hard_probe_raw.row_names,
                    {str(k): float(v) for k, v in hard_probe_raw.thresholds.items()},
                )
                sd_mult = np.asarray(
                    bad_hard_ckpt["alm"]["resume_policy"]["sufficient_decrease_multipliers"],
                    dtype=np.float64,
                )
                sd_pen = float(bad_hard_ckpt["alm"]["resume_policy"]["sufficient_decrease_penalty"])
                hard_norm = np.asarray(hard_probe_raw.hard_values, dtype=np.float64) / np.asarray(
                    hard_probe_res.scales, dtype=np.float64
                )
                bad_hard_ckpt["alm"]["resume_policy"]["sufficient_decrease_measure"] = float(
                    np.max(np.abs(np.maximum(hard_norm, -sd_mult / sd_pen)))
                )
                if bad_hard_ckpt["alm"]["resume_policy"]["completed_action"] == "dual_update":
                    dual_norm = np.asarray(
                        hard_probe_raw.dual_update_values, dtype=np.float64
                    ) / np.asarray(hard_probe_res.scales, dtype=np.float64)
                    bad_hard_ckpt["alm"]["multipliers"] = np.maximum(
                        0.0, sd_mult + sd_pen * dual_norm
                    ).tolist()
                hard_ckpt_path.write_text(
                    json.dumps(bad_hard_ckpt, indent=2), encoding="utf-8"
                )
                (hard_dir / "alm_state.partial.json").write_text(
                    json.dumps(bad_hard_ckpt["alm"], indent=2), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, "hardware-search policy"):
                    rss.main(
                        self._build_argv(
                            hard_dir,
                            extra=hard_extra
                            + ["--resume-solver-checkpoint", str(hard_ckpt_path)],
                        )
                    )
                self.assertEqual(hard_trace_path.read_bytes(), hard_before_bytes)

    def test_fresh_run_rejects_nonfinite_initial_evaluation_without_writing_checkpoint(self):
        """M4 blocker: fresh run with non-finite initial hard row refuses and writes no checkpoint."""
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "nonfinite_init"
            original_hard_rows = sso.SingleStageProblem._hard_row_values

            def nan_hard_rows(problem_self, thresholds):
                rows = np.array(
                    original_hard_rows(problem_self, thresholds),
                    dtype=np.float64,
                    copy=True,
                )
                rows[0] = float("nan")
                return rows

            with mock.patch.object(
                sso.SingleStageProblem, "_hard_row_values", autospec=True, side_effect=nan_hard_rows
            ):
                with self.assertRaisesRegex(ValueError, "initial evaluation is not finite"):
                    rss.main(
                        self._build_argv(
                            out_dir,
                            extra=["--maxiter", "0", "--hardware-search-mode", "warn"],
                        )
                    )
            self.assertFalse((out_dir / "solver_state_checkpoint.json").exists())
            self.assertFalse((out_dir / "results.json").exists())

    def test_penalty_nonfinite_trial_hard_rows_reports_nonfinite_diagnostics(self):
        """M4 major: penalty trials with solved surface + non-finite hard rows record nonfinite_evaluation."""
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "nonfinite_penalty_trials"
            original_hard_rows = sso.SingleStageProblem._hard_row_values
            call_count = {"n": 0}

            def nan_after_initial(problem_self, thresholds):
                call_count["n"] += 1
                rows = np.array(
                    original_hard_rows(problem_self, thresholds),
                    dtype=np.float64,
                    copy=True,
                )
                if call_count["n"] > 1:
                    rows[0] = float("nan")
                return rows

            with mock.patch.object(
                sso.SingleStageProblem,
                "_hard_row_values",
                autospec=True,
                side_effect=nan_after_initial,
            ):
                rc = rss.main(
                    self._build_argv(
                        out_dir,
                        extra=[
                            "--maxiter",
                            "2",
                            "--hardware-search-mode",
                            "warn",
                            "--single-stage-qs-weight",
                            "1.0",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIs(results["OPTIMIZER_SUCCESS"], False)
            self.assertEqual(results["SEARCH_STEP_IT"], 0)
            self.assertGreater(results["SEARCH_STEP_SURFACE_SOLVE_SUCCESSES"], 0)
            self.assertGreater(results["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], 0)
            self.assertIn("nonfinite_evaluation", results["TERMINATION_MESSAGE"])
            self.assertNotIn("surface_solve_failed", results["TERMINATION_MESSAGE"])
            trace_rows = [
                json.loads(line)
                for line in (out_dir / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertTrue(trace_rows)
            trace_solve_ok = sum(
                1 for row in trace_rows if row.get("surface_solve_success") is True
            )
            trace_nonfinite = sum(
                1
                for row in trace_rows
                if row.get("rejection_reason") == "nonfinite_evaluation"
            )
            trace_solve_rejects = sum(
                1 for row in trace_rows if row.get("rejection_reason") == "surface_solve"
            )
            self.assertEqual(results["SEARCH_STEP_SURFACE_SOLVE_SUCCESSES"], trace_solve_ok)
            self.assertEqual(
                results["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], trace_nonfinite
            )
            self.assertEqual(
                results["SEARCH_STEP_SURFACE_SOLVE_REJECTS"], trace_solve_rejects
            )
            self.assertEqual(trace_nonfinite, trace_solve_ok)

    def test_resumed_penalty_nonfinite_continuation_never_reports_convergence(self):
        """M4 major: resumed penalty runs judge termination from current-process deltas."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_hard_rows = sso.SingleStageProblem._hard_row_values

            # (a) Seed checkpoint with --maxiter 0 + --gtol 1e-8, resumed when
            # the sole continuation evaluation produces non-finite hard rows.
            seed_a = root / "seed_gtol"
            extra_a = [
                "--maxiter",
                "0",
                "--hardware-search-mode",
                "warn",
                "--single-stage-qs-weight",
                "1.0",
                "--gtol",
                "1e-8",
            ]
            self.assertEqual(rss.main(self._build_argv(seed_a, extra=extra_a)), 0)
            cont_gtol_dir = root / "cont_gtol"

            def nan_all_search_evals(problem_self, thresholds):
                rows = np.array(
                    original_hard_rows(problem_self, thresholds),
                    dtype=np.float64,
                    copy=True,
                )
                rows[0] = float("nan")
                return rows

            with mock.patch.object(
                sso.SingleStageProblem,
                "_hard_row_values",
                autospec=True,
                side_effect=nan_all_search_evals,
            ):
                rc_a = rss.main(
                    self._build_argv(
                        cont_gtol_dir,
                        extra=extra_a
                        + [
                            "--resume-solver-checkpoint",
                            str(seed_a / "solver_state_checkpoint.json"),
                            "--resume-solver-continuation-maxiter",
                            "2",
                        ],
                    )
                )
            self.assertEqual(rc_a, 0)
            res_a = json.loads(
                (cont_gtol_dir / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(res_a["OPTIMIZER_SUCCESS"], False)
            self.assertEqual(res_a["SEARCH_STEP_IT"], 0)
            self.assertGreater(res_a["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], 0)
            self.assertIn("nonfinite_evaluation", res_a["TERMINATION_MESSAGE"])

            # (b) Seed checkpoint with 1 previously accepted iteration, resumed
            # when every continuation evaluation produces non-finite hard rows.
            seed_b = root / "seed_one_step"
            extra_b = [
                "--maxiter",
                "1",
                "--hardware-search-mode",
                "warn",
                "--single-stage-qs-weight",
                "1.0",
                "--penalty-max-step-displacement-mm",
                "20.0",
                "--gtol",
                "1e-8",
            ]
            self.assertEqual(rss.main(self._build_argv(seed_b, extra=extra_b)), 0)
            seed_b_res = json.loads(
                (seed_b / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(seed_b_res["SEARCH_STEP_IT"], 1)
            cont_trials_dir = root / "cont_trials"

            with mock.patch.object(
                sso.SingleStageProblem,
                "_hard_row_values",
                autospec=True,
                side_effect=nan_all_search_evals,
            ):
                rc_b = rss.main(
                    self._build_argv(
                        cont_trials_dir,
                        extra=extra_b
                        + [
                            "--resume-solver-checkpoint",
                            str(seed_b / "solver_state_checkpoint.json"),
                            "--resume-solver-continuation-maxiter",
                            "2",
                        ],
                    )
                )
            self.assertEqual(rc_b, 0)
            res_b = json.loads(
                (cont_trials_dir / "results.json").read_text(encoding="utf-8")
            )
            self.assertIs(res_b["OPTIMIZER_SUCCESS"], False)
            self.assertEqual(res_b["SEARCH_STEP_IT"], 1)
            self.assertGreater(res_b["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], 0)
            self.assertIn("nonfinite_evaluation", res_b["TERMINATION_MESSAGE"])
            self.assertNotIn("ABNORMAL", res_b["TERMINATION_MESSAGE"])

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_two_file_crash_window_recovery_and_second_relocated_restart(self):
        """Blocker 3 & Major 5: crash between solver_state_checkpoint and alm_state.partial,
        recover into a relocated folder, interrupt again, and perform a second restart."""
        base_extra = [
            "--constraint-method",
            "alm",
            "--length-weight",
            "0",
            "--hardware-search-mode",
            "warn",
            "--alm-max-outer-iters",
            "4",
            "--alm-inner-chunk-maxiter",
            "1",
            "--maxiter",
            "20",
            "--curvature-threshold",
            "8.0",
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run1_dir = root / "run1"
            original_write_alm = alm_adapter.write_alm_partial_state
            calls = {"count": 0}

            def crash_between_files(out_dir, checkpoint):
                calls["count"] += 1
                if calls["count"] == 2:
                    # Crash BEFORE writing gen-1 alm_state.partial.json;
                    # solver_state_checkpoint.json ALREADY holds gen 1!
                    raise OSError("simulated crash in two-file publication window")
                return original_write_alm(out_dir, checkpoint)

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=crash_between_files
            ):
                with self.assertRaises(OSError):
                    rss.main(self._build_argv(run1_dir, extra=base_extra))

            primary_ckpt = json.loads(
                (run1_dir / "solver_state_checkpoint.json").read_text(encoding="utf-8")
            )
            secondary_ckpt = json.loads(
                (run1_dir / "alm_state.partial.json").read_text(encoding="utf-8")
            )
            primary_gen = int(
                primary_ckpt["alm"]["resume_policy"]["completed_outer_iterations"]
            )
            secondary_gen = int(
                secondary_ckpt["resume_policy"]["completed_outer_iterations"]
            )
            self.assertGreater(primary_gen, secondary_gen)

            # First restart into a NEW relocated folder, interrupting after one more boundary.
            reloc_dir = root / "relocated"
            reloc_calls = {"count": 0}

            def stop_reloc(out_dir, checkpoint):
                path = original_write_alm(out_dir, checkpoint)
                reloc_calls["count"] += 1
                if reloc_calls["count"] == 1:
                    raise OSError("simulated second crash in relocated folder")
                return path

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_reloc
            ):
                with self.assertRaises(OSError):
                    rss.main(
                        self._build_argv(
                            reloc_dir,
                            extra=base_extra
                            + [
                                "--resume-solver-checkpoint",
                                str(run1_dir / "solver_state_checkpoint.json"),
                            ],
                        )
                    )
            reloc_trace_lines = [
                json.loads(line)
                for line in (reloc_dir / "evaluation_trace.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertTrue(reloc_trace_lines)
            self.assertEqual(
                reloc_trace_lines[0]["index"], int(primary_ckpt["trace_next_index"])
            )
            self.assertGreater(reloc_trace_lines[0]["index"], 0)
            reloc_ckpt = json.loads(
                (reloc_dir / "solver_state_checkpoint.json").read_text(encoding="utf-8")
            )
            reloc_gen = int(
                reloc_ckpt["alm"]["resume_policy"]["completed_outer_iterations"]
            )
            self.assertEqual(reloc_gen, primary_gen + 1)

            # Second restart inside the SAME relocated folder must succeed cleanly!
            rc = rss.main(
                self._build_argv(
                    reloc_dir,
                    extra=base_extra
                    + [
                        "--resume-solver-checkpoint",
                        str(reloc_dir / "solver_state_checkpoint.json"),
                    ],
                )
            )
            self.assertEqual(rc, 0)
            final_ckpt = json.loads(
                (reloc_dir / "solver_state_checkpoint.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                int(final_ckpt["alm"]["resume_policy"]["completed_outer_iterations"]),
                4,
            )

    def test_saved_packet_reflects_live_winding_surface_radius(self):
        """Major 6: outgoing packet metadata uses live winding surface rc(0,0)."""
        surf = SurfaceRZFourier(nfp=1, stellsym=True, mpol=1, ntor=0)
        surf.set_rc(0, 0, 3.02)
        surf.set_rc(1, 0, 0.55)
        surf.set_zs(1, 0, 0.55)
        cws = CurveCWSFourierCPP(32, 2, surf, G=0, H=0)
        original_curves = self.problem._banana_curves
        self.problem._banana_curves = (cws,)
        try:
            fields = rss._packet_fields_for_write(self.prepared, self.problem)
        finally:
            self.problem._banana_curves = original_curves
        self.assertAlmostEqual(fields.winding_r0_coefficient_m, 3.02, places=9)
        self.assertAlmostEqual(fields.winding_major_radius_m, float(surf.major_radius()), places=9)
        self.assertAlmostEqual(fields.winding_minor_radius_m, float(surf.minor_radius()), places=9)
        self.assertAlmostEqual(fields.banana_surf_radius_m, float(surf.minor_radius()), places=9)

    def test_lcfs_violation_blocks_best_feasible_and_final_feasibility(self):
        """Finding 1: active LCFS violation blocks best_feasible and FINAL_FEASIBILITY_OK."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Build a packet with banana_surf_radius=1.0 so edge_envelope violates
            # lcfs_inboard_edge (+0.55 m) while all hardware rows pass.
            tight_packet_dir = root / "tight_packet"
            tight_packet_dir.mkdir()
            bs = self.problem.biot_savart
            fields = dataclasses.replace(
                rss._packet_fields_for_write(self.prepared, self.problem),
                banana_surf_radius_m=1.0,
            )
            pkt = handoff.write_resume_packet(
                tight_packet_dir,
                biot_savart=bs,
                boozer_surface=self.problem.boozer_surface,
                iota=self.prepared.packet.iota,
                G=self.prepared.packet.G,
                fields=fields,
                stem="tight",
                device=self.device,
            )
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(_synthetic_device_spec_values()), encoding="utf-8")

            def _argv(out_dir: Path, extra: list[str]) -> list[str]:
                return [
                    "--device-spec",
                    str(spec_path),
                    "--equilibrium-path",
                    str(WOUT),
                    "--resume-bs-path",
                    str(pkt.bs_path),
                    "--resume-surface-path",
                    str(pkt.surface_path),
                    "--nphi",
                    "9",
                    "--ntheta",
                    "9",
                    "--mpol",
                    "2",
                    "--ntor",
                    "0",
                    "--vol-target",
                    repr(float(self.packet_volume)),
                    "--constraint-weight",
                    "100",
                    "--offgrid-flux-surface-max-bn-over-b",
                    "1.0",
                    "--single-stage-qs-weight",
                    "0",
                    "--vessel-keepout-weight",
                    "0",
                    "--allow-off-spec",
                    *extra,
                    "--output-root",
                    str(out_dir),
                ]

            lcfs_cases = [
                ("penalty", ["--constraint-method", "penalty", "--maxiter", "1", "--gtol", "1e-15"]),
            ]
            if alm_adapter.alm_available():
                lcfs_cases.append(
                    (
                        "alm",
                        [
                            "--constraint-method",
                            "alm",
                            "--length-weight",
                            "0.0",
                            "--hardware-search-mode",
                            "warn",
                            "--alm-max-outer",
                            "1",
                            "--alm-inner-chunk-maxiter",
                            "1",
                            "--maxiter",
                            "1",
                        ],
                    )
                )
            for method, extra_method in lcfs_cases:
                with self.subTest(method=method):
                    out_centered = root / f"{method}_centered"
                    self.assertEqual(
                        rss.main(
                            _argv(out_centered, extra_method + ["--lcfs-constraint-mode", "centered"])
                        ),
                        0,
                    )
                    res_c = json.loads((out_centered / "results.json").read_text(encoding="utf-8"))
                    self.assertTrue(res_c["HARDWARE_CONSTRAINTS_OK"])
                    self.assertTrue(res_c["FINAL_FEASIBILITY_OK"])

                    out_env = root / f"{method}_edge_envelope"
                    self.assertEqual(
                        rss.main(
                            _argv(
                                out_env,
                                extra_method + ["--lcfs-constraint-mode", "edge_envelope"],
                            )
                        ),
                        0,
                    )
                    res_e = json.loads((out_env / "results.json").read_text(encoding="utf-8"))
                    self.assertTrue(res_e["HARDWARE_CONSTRAINTS_OK"])
                    self.assertFalse(res_e["FINAL_FEASIBILITY_OK"])
                    self.assertFalse(res_e["BEST_FEASIBLE_AVAILABLE"])
                    self.assertFalse((out_env / "best_feasible" / "results.json").exists())

    def test_scaled_current_banana_coil_unfixes_shared_leaf_when_allowed(self):
        """Finding 3: ScaledCurrent banana coils unfix their shared leaf Current once."""
        for use_scaled in (False, True):
            for hold in (False, True):
                with self.subTest(use_scaled=use_scaled, hold=hold):
                    tf_coils = [Coil(_curve(4.0, 0.0), Current(-1000.0))]
                    leaf = Current(1.0) if use_scaled else Current(0.1)
                    b_cur_0 = ScaledCurrent(leaf, 0.1) if use_scaled else leaf
                    b_cur_1 = ScaledCurrent(leaf, 0.1) if use_scaled else leaf
                    banana_coils = [
                        Coil(_curve(2.8, 0.5, a=0.3, b=0.3), b_cur_0),
                        Coil(_curve(2.8, 2.0, a=0.3, b=0.3), b_cur_1),
                    ]
                    bs = BiotSavart(tf_coils + banana_coils)
                    groups = handoff.CoilGroups(tf=(0, 1), banana=(1, 2))
                    sso._fix_and_unfix_coils(
                        bs,
                        SimpleNamespace(coil_groups=groups),
                        SimpleNamespace(hold_banana_current=hold),
                    )
                    free_names = list(bs.dof_names)
                    current_free = [n for n in free_names if "Current" in n]
                    # TF current stays fixed in every case.
                    self.assertEqual(len(tf_coils[0].current.dof_names), 0)
                    if hold:
                        self.assertEqual(current_free, [])
                    else:
                        # Exactly one shared free leaf current DOF for both banana coils.
                        self.assertEqual(len(current_free), 1)
                        # Moving the single leaf moves both banana coils together.
                        leaf.x = np.array([leaf.x[0] * 1.5])
                        self.assertAlmostEqual(
                            banana_coils[0].current.get_value(),
                            banana_coils[1].current.get_value(),
                            places=12,
                        )
                        self.assertAlmostEqual(
                            banana_coils[0].current.get_value(), 0.15, places=12
                        )

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_resume_enforces_remaining_inner_budget_and_explicit_extension(self):
        """Finding 7: ordinary ALM restart spends only remaining inner iterations; continuation extends."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_extra = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0.0",
                "--hardware-search-mode",
                "warn",
                "--curvature-threshold",
                "8.0",
                "--alm-max-outer",
                "4",
                "--alm-inner-chunk-maxiter",
                "2",
                "--maxiter",
                "3",
            ]
            fresh_dir = root / "fresh"
            self.assertEqual(rss.main(self._build_argv(fresh_dir, extra=base_extra)), 0)
            fresh_res = json.loads((fresh_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(fresh_res["ALM_NIT"], 3)

            part_dir = root / "part"
            original_write = alm_adapter.write_alm_partial_state

            def stop_after_first_outer(out_dir, chk):
                path = original_write(out_dir, chk)
                if int(chk.payload["resume_policy"]["completed_outer_iterations"]) == 1:
                    raise RuntimeError("simulated interrupt after outer 1")
                return path

            with mock.patch.object(
                alm_adapter,
                "write_alm_partial_state",
                side_effect=stop_after_first_outer,
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interrupt"):
                    rss.main(self._build_argv(part_dir, extra=base_extra))

            resumed_dir = root / "resumed"
            self.assertEqual(
                rss.main(
                    self._build_argv(
                        resumed_dir,
                        extra=base_extra
                        + [
                            "--resume-solver-checkpoint",
                            str(part_dir / "solver_state_checkpoint.json"),
                        ],
                    )
                ),
                0,
            )
            resumed_res = json.loads((resumed_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed_res["ALM_NIT"], fresh_res["ALM_NIT"])
            self.assertEqual(resumed_res["SEARCH_STEP_IT"], fresh_res["SEARCH_STEP_IT"])
            self.assertEqual(resumed_res["ALM_HISTORY_LENGTH"], fresh_res["ALM_HISTORY_LENGTH"])

            # A non-terminal checkpoint whose inner budget is already exhausted
            # (--maxiter 2, --alm-inner-chunk-maxiter 2, interrupted after outer 1 with 2 spent)
            # must exit cleanly with 0 extra inner work on plain restart, and extend work
            # only when --resume-solver-continuation-maxiter is explicitly supplied.
            zero_base = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0.0",
                "--hardware-search-mode",
                "warn",
                "--curvature-threshold",
                "8.0",
                "--alm-max-outer",
                "4",
                "--alm-inner-chunk-maxiter",
                "2",
                "--maxiter",
                "2",
            ]
            part_zero_dir = root / "part_zero"
            with mock.patch.object(
                alm_adapter,
                "write_alm_partial_state",
                side_effect=stop_after_first_outer,
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interrupt"):
                    rss.main(self._build_argv(part_zero_dir, extra=zero_base))
            zero_ckpt = json.loads(
                (part_zero_dir / "solver_state_checkpoint.json").read_text(encoding="utf-8")
            )
            self.assertEqual(int(zero_ckpt["remaining_inner_maxiter"]), 0)

            zero_dir = root / "zero_remaining"
            self.assertEqual(
                rss.main(
                    self._build_argv(
                        zero_dir,
                        extra=zero_base
                        + [
                            "--resume-solver-checkpoint",
                            str(part_zero_dir / "solver_state_checkpoint.json"),
                        ],
                    )
                ),
                0,
            )
            zero_res = json.loads((zero_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(zero_res["ALM_NIT"], 2)
            self.assertEqual(zero_res["ALM_TERMINATION_REASON"], "process_budget_exhausted")

            # Explicit continuation budget on the exhausted non-terminal checkpoint extends work.
            ext_dir = root / "extended"
            self.assertEqual(
                rss.main(
                    self._build_argv(
                        ext_dir,
                        extra=zero_base
                        + [
                            "--resume-solver-checkpoint",
                            str(part_zero_dir / "solver_state_checkpoint.json"),
                            "--resume-solver-continuation-maxiter",
                            "2",
                        ],
                    )
                ),
                0,
            )
            ext_res = json.loads((ext_dir / "results.json").read_text(encoding="utf-8"))
            self.assertGreater(ext_res["ALM_NIT"], 2)

    def test_penalty_resume_preserves_best_feasible_across_zero_work_worse_cont_and_new_dir(self):
        """Finding 8: resumed penalty runs preserve best_feasible across 0 work, worse step, and new dir."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_extra = [
                "--constraint-method",
                "penalty",
                "--lcfs-constraint-mode",
                "centered",
                "--maxiter",
                "1",
                "--gtol",
                "1e-15",
            ]
            run1_dir = root / "run1"
            self.assertEqual(rss.main(self._build_argv(run1_dir, extra=base_extra)), 0)
            res1 = json.loads((run1_dir / "results.json").read_text(encoding="utf-8"))
            self.assertTrue(res1["FINAL_FEASIBILITY_OK"])
            self.assertTrue(res1["BEST_FEASIBLE_AVAILABLE"])
            best1 = json.loads(
                (run1_dir / "best_feasible" / "best_feasible_results.json").read_text(
                    encoding="utf-8"
                )
            )

            # (a) Same directory, 0 work left.
            self.assertEqual(
                rss.main(
                    self._build_argv(
                        run1_dir,
                        extra=base_extra
                        + [
                            "--resume-solver-checkpoint",
                            str(run1_dir / "solver_state_checkpoint.json"),
                        ],
                    )
                ),
                0,
            )
            res_same = json.loads((run1_dir / "results.json").read_text(encoding="utf-8"))
            self.assertTrue(res_same["BEST_FEASIBLE_AVAILABLE"])
            self.assertTrue((run1_dir / "best_feasible" / "best_feasible_results.json").is_file())

            # (b) New output directory, 0 work left -> best_feasible packet materialized there.
            reloc_dir = root / "relocated"
            self.assertEqual(
                rss.main(
                    self._build_argv(
                        reloc_dir,
                        extra=base_extra
                        + [
                            "--resume-solver-checkpoint",
                            str(run1_dir / "solver_state_checkpoint.json"),
                        ],
                    )
                ),
                0,
            )
            res_reloc = json.loads((reloc_dir / "results.json").read_text(encoding="utf-8"))
            self.assertTrue(res_reloc["BEST_FEASIBLE_AVAILABLE"])
            best_reloc = json.loads(
                (reloc_dir / "best_feasible" / "best_feasible_results.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertAlmostEqual(
                float(best_reloc["objective_J"]),
                float(best1["objective_J"]),
                places=12,
            )

            # (c) Worse continuation must NOT overwrite the better resumed best_feasible.
            worse_dir = root / "worse_cont"
            original_eval = sso.SingleStageProblem.value_and_grad

            def worse_eval(problem_self, x, *args, **kwargs):
                val, grad = original_eval(problem_self, x, *args, **kwargs)
                return float(val) + 1e3, grad

            with mock.patch.object(
                sso.SingleStageProblem,
                "value_and_grad",
                autospec=True,
                side_effect=worse_eval,
            ):
                self.assertEqual(
                    rss.main(
                        self._build_argv(
                            worse_dir,
                            extra=base_extra
                            + [
                                "--resume-solver-checkpoint",
                                str(run1_dir / "solver_state_checkpoint.json"),
                                "--resume-solver-continuation-maxiter",
                                "1",
                            ],
                        )
                    ),
                    0,
                )
            res_worse = json.loads((worse_dir / "results.json").read_text(encoding="utf-8"))
            self.assertTrue(res_worse["BEST_FEASIBLE_AVAILABLE"])
            best_worse = json.loads(
                (worse_dir / "best_feasible" / "best_feasible_results.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertLess(
                float(best_worse["objective_J"]),
                float(best1["objective_J"]) + 10.0,
            )

    def test_resumed_penalty_zero_qs_one_iter_false_convergence_guard(self):
        """Round-7 advisory: 1-iter zero-QS --gtol 1e-8 resumed penalty with non-finite cont never claims convergence."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_dir = root / "seed_zero_qs"
            extra = [
                "--maxiter",
                "1",
                "--hardware-search-mode",
                "warn",
                "--single-stage-qs-weight",
                "0.0",
                "--gtol",
                "1e-8",
            ]
            self.assertEqual(rss.main(self._build_argv(seed_dir, extra=extra)), 0)
            original_hard_rows = sso.SingleStageProblem._hard_row_values

            def nan_rows(problem_self, thresholds):
                rows = np.array(
                    original_hard_rows(problem_self, thresholds),
                    dtype=np.float64,
                    copy=True,
                )
                rows[0] = float("nan")
                return rows

            cont_dir = root / "cont_zero_qs"
            with mock.patch.object(
                sso.SingleStageProblem,
                "_hard_row_values",
                autospec=True,
                side_effect=nan_rows,
            ):
                rc = rss.main(
                    self._build_argv(
                        cont_dir,
                        extra=extra
                        + [
                            "--resume-solver-checkpoint",
                            str(seed_dir / "solver_state_checkpoint.json"),
                            "--resume-solver-continuation-maxiter",
                            "1",
                        ],
                    )
                )
            self.assertEqual(rc, 0)
            res = json.loads((cont_dir / "results.json").read_text(encoding="utf-8"))
            self.assertIs(res["OPTIMIZER_SUCCESS"], False)
            self.assertGreater(res["SEARCH_STEP_NONFINITE_EVALUATION_REJECTS"], 0)

    def test_r8_r9_dependency_independent_guards_shared_tf_trace_and_penalty_tamper(self):
        """R8/R9 dependency-independent guards: TF graph/DOF sharing, missing ALM trace preservation, penalty tamper."""
        # 1. Blocker F3: ScaledCurrent, CurrentSum, and shared-DOFs Current sharing TF current are all rejected.
        shared_leaf = Current(-1000.0)
        extra_leaf = Current(50.0)
        alias_leaf = Current(-1000.0, dofs=shared_leaf.dofs)
        groups = handoff.CoilGroups(tf=(0, 1), banana=(1, 1))
        for label, banana_cur in (
            ("scaled", ScaledCurrent(shared_leaf, -0.1)),
            ("sum", CurrentSum(shared_leaf, extra_leaf)),
            ("shared_dofs", alias_leaf),
        ):
            with self.subTest(sharing=label):
                tf_coil = Coil(_curve(4.0, 0.0), shared_leaf)
                banana_coil = Coil(_curve(2.8, 0.5, a=0.3, b=0.3), banana_cur)
                bs_shared = BiotSavart([tf_coil, banana_coil])
                with self.assertRaisesRegex(ValueError, "shares an underlying Current"):
                    sso._fix_and_unfix_coils(
                        bs_shared,
                        SimpleNamespace(coil_groups=groups),
                        SimpleNamespace(hold_banana_current=False),
                    )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            # 2. Blocker F11: missing ALM dependency (either measurement or entire package)
            #    fails BEFORE touching an existing trace.
            trace_dir = root / "preserve_trace"
            trace_dir.mkdir()
            trace_file = trace_dir / "evaluation_trace.jsonl"
            original_trace = b'{"index": 0, "kept": true}\n' * 10
            trace_file.write_bytes(original_trace)
            for core_avail, meas_avail, pattern in (
                (True, False, "simsopt_alm.measurement"),
                (False, False, "optional simsopt-alm"),
            ):
                with self.subTest(core_avail=core_avail, meas_avail=meas_avail):
                    with mock.patch.object(
                        alm_adapter, "_ALM_CORE_AVAILABLE", core_avail
                    ), mock.patch.object(
                        alm_adapter, "_MEASUREMENT_AVAILABLE", meas_avail
                    ):
                        with self.assertRaisesRegex(RuntimeError, pattern):
                            rss.main(
                                self._build_argv(
                                    trace_dir,
                                    extra=[
                                        "--constraint-method",
                                        "alm",
                                        "--length-weight",
                                        "0.0",
                                        "--maxiter",
                                        "1",
                                    ],
                                )
                            )
                    self.assertEqual(trace_file.read_bytes(), original_trace)

            # 3. Major F7 & F8: tampered remaining_inner_maxiter, best_feasible.objective_J,
            #    and best_feasible.accepted_iteration are rejected before touching outputs.
            pen_dir = root / "pen_seed"
            pen_extra = [
                "--constraint-method",
                "penalty",
                "--lcfs-constraint-mode",
                "centered",
                "--maxiter",
                "1",
                "--gtol",
                "1e-15",
            ]
            self.assertEqual(rss.main(self._build_argv(pen_dir, extra=pen_extra)), 0)
            ckpt_path = pen_dir / "solver_state_checkpoint.json"
            base_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))

            tamper_cases = [
                (
                    "bad_rem_inner",
                    lambda c: c.__setitem__("remaining_inner_maxiter", 3),
                    "remaining_inner_maxiter",
                ),
                (
                    "bad_bf_iter",
                    lambda c: c["best_feasible"].__setitem__("accepted_iteration", 300),
                    "best_feasible.accepted_iteration",
                ),
                (
                    "bad_bf_obj",
                    lambda c: c["best_feasible"].__setitem__("objective_J", -777.0),
                    "best_feasible.objective_J",
                ),
            ]
            for label, mutator, regex in tamper_cases:
                with self.subTest(case=label):
                    tampered = copy.deepcopy(base_ckpt)
                    mutator(tampered)
                    bad_path = root / f"{label}.json"
                    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, regex):
                        rss.main(
                            self._build_argv(
                                root / f"out_{label}",
                                extra=pen_extra + ["--resume-solver-checkpoint", str(bad_path)],
                            )
                        )

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_r8_r9_alm_resume_hard_policy_nested_incumbent_history_and_zero_budget(self):
        """R8/R9 ALM resume guards: hard policy on accepted_incumbent, nested alm.best_feasible, coordinated budget tamper, zero-budget diagnostics."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            alm_extra = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0.0",
                "--hardware-search-mode",
                "warn",
                "--curvature-threshold",
                "8.0",
                "--alm-max-outer",
                "4",
                "--alm-inner-chunk-maxiter",
                "2",
                "--maxiter",
                "2",
            ]
            part_dir = root / "alm_zero_part"
            orig_write = alm_adapter.write_alm_partial_state

            def stop_after_1(out_dir, chk):
                p = orig_write(out_dir, chk)
                if int(chk.payload["resume_policy"]["completed_outer_iterations"]) == 1:
                    raise RuntimeError("stop_after_1")
                return p

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_after_1
            ):
                with self.assertRaisesRegex(RuntimeError, "stop_after_1"):
                    rss.main(self._build_argv(part_dir, extra=alm_extra))
            zero_ckpt_path = part_dir / "solver_state_checkpoint.json"
            base_alm_ckpt = json.loads(zero_ckpt_path.read_text(encoding="utf-8"))

            # 1. Coordinated budget tamper variants rejected before opening trace:
            #    (a) total_inner_iterations=0 + remaining=2 (history mismatch)
            #    (b) runtime_inner_maxiter=4 + remaining=2 without continuation
            #    (c) cleared history + total_inner_iterations=0 + remaining=2
            #    (d) zeroed history inner_iterations + total_inner_iterations=0 + remaining=2
            budget_tamper_cases = [
                (
                    "hist_mismatch",
                    lambda c: (
                        c["alm"]["resume_policy"].__setitem__("total_inner_iterations", 0),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "total_inner_iterations",
                ),
                (
                    "inflated_runtime",
                    lambda c: (
                        c.__setitem__("runtime_inner_maxiter", 4),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "runtime_inner_maxiter exceeds --maxiter",
                ),
                (
                    "cleared_history",
                    lambda c: (
                        c["alm"].__setitem__("history", []),
                        c["alm"]["resume_policy"].__setitem__("total_inner_iterations", 0),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "must not be empty",
                ),
                (
                    "zeroed_history_iters",
                    lambda c: (
                        [e.__setitem__("inner_iterations", 0) for e in c["alm"]["history"]],
                        c["alm"]["resume_policy"].__setitem__("total_inner_iterations", 0),
                        c.__setitem__("accepted_iterations", 0),
                        c["run_counters"].__setitem__("accepted_iterations", 0),
                        c.__setitem__("remaining_maxiter", c["runtime_maxiter"]),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "cannot be 0",
                ),
                (
                    "forged_projected_x0",
                    lambda c: (
                        [e.__setitem__("inner_iterations", 0) for e in c["alm"]["history"]],
                        c["alm"]["resume_policy"].__setitem__("total_inner_iterations", 0),
                        c.__setitem__("accepted_iterations", 0),
                        c["run_counters"].__setitem__("accepted_iterations", 0),
                        c.__setitem__("remaining_maxiter", c["runtime_maxiter"]),
                        c["alm"].__setitem__("projected_initial_x0", list(c["alm"]["x"])),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "projected_initial_x0 disagrees",
                ),
                (
                    "forged_initial_x0",
                    lambda c: (
                        [e.__setitem__("inner_iterations", 0) for e in c["alm"]["history"]],
                        c["alm"]["resume_policy"].__setitem__("total_inner_iterations", 0),
                        c.__setitem__("accepted_iterations", 0),
                        c["run_counters"].__setitem__("accepted_iterations", 0),
                        c.__setitem__("remaining_maxiter", c["runtime_maxiter"]),
                        c["alm"].__setitem__("initial_x0", list(c["alm"]["x"])),
                        c["alm"].__setitem__("projected_initial_x0", list(c["alm"]["x"])),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "alm.initial_x0 disagrees",
                ),
                (
                    "inner_below_accepted",
                    lambda c: (
                        [e.__setitem__("inner_iterations", 0) for e in c["alm"]["history"]],
                        c["alm"]["resume_policy"].__setitem__("total_inner_iterations", 0),
                        c.__setitem__("remaining_inner_maxiter", 2),
                    ),
                    "less than accepted_iterations",
                ),
                (
                    "truncated_history_head",
                    lambda c: (
                        c["alm"]["history"][0].__setitem__("outer_iteration", 2),
                        c["alm"]["resume_policy"].__setitem__("completed_outer_iterations", 2),
                    ),
                    "starts past outer_iteration 1",
                ),
            ]
            for label, mutator, regex in budget_tamper_cases:
                with self.subTest(budget_tamper=label):
                    tampered = copy.deepcopy(base_alm_ckpt)
                    mutator(tampered)
                    t_path = root / f"coord_{label}.json"
                    t_path.write_text(json.dumps(tampered), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, regex):
                        rss.main(
                            self._build_argv(
                                root / f"coord_out_{label}",
                                extra=alm_extra + ["--resume-solver-checkpoint", str(t_path)],
                            )
                        )

            # In-place tamper lowering both total_inner_iterations and history[0].inner_iterations
            # from 2 to 1 is caught against sibling alm_state.partial.json.
            inplace_dir = root / "inplace_tamper_check"
            shutil.copytree(part_dir, inplace_dir)
            inplace_ckpt_path = inplace_dir / "solver_state_checkpoint.json"
            inplace_ckpt = json.loads(inplace_ckpt_path.read_text(encoding="utf-8"))
            inplace_ckpt["alm"]["resume_policy"]["total_inner_iterations"] = 1
            inplace_ckpt["alm"]["history"][0]["inner_iterations"] = 1
            inplace_ckpt["remaining_inner_maxiter"] = 1
            inplace_ckpt_path.write_text(json.dumps(inplace_ckpt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sibling alm_state.partial.json"):
                rss.main(
                    self._build_argv(
                        root / "inplace_out",
                        extra=alm_extra
                        + ["--resume-solver-checkpoint", str(inplace_ckpt_path)],
                    )
                )

            # 2. Mixed alm.x vs accepted_incumbent.x on zero-budget exit recomputes live J,
            #    scales, and feasibility from the exported accepted_incumbent.x geometry.
            mixed_ckpt = copy.deepcopy(base_alm_ckpt)
            mixed_ckpt["accepted_incumbent"]["x"][8] = 0.23
            mixed_ckpt["accepted_incumbent"]["J"] = -999.0
            mixed_path = root / "mixed_zero_ckpt.json"
            mixed_path.write_text(json.dumps(mixed_ckpt), encoding="utf-8")
            zero_out = root / "alm_zero_out"
            self.assertEqual(
                rss.main(
                    self._build_argv(
                        zero_out,
                        extra=alm_extra + ["--resume-solver-checkpoint", str(mixed_path)],
                    )
                ),
                0,
            )
            zero_res = json.loads((zero_out / "results.json").read_text(encoding="utf-8"))
            for key in (
                "ALM_RAW_CONSTRAINT_VALUES",
                "ALM_NORMALIZED_CONSTRAINT_VALUES",
                "ALM_CONSTRAINT_SCALES",
                "ALM_BEST_FEASIBLE_X",
                "ALM_NIT",
                "ALM_OUTER_ITERATIONS",
                "ALM_HISTORY_LENGTH",
            ):
                self.assertIn(key, zero_res)
            self.assertEqual(zero_res["ALM_NIT"], 2)
            # Compare exported FINAL_OBJECTIVE_J and ALM_CONSTRAINT_SCALES numerically
            # against an independent evaluation of the same ALM problem at accepted_incumbent.x.
            acc_x = np.asarray(mixed_ckpt["accepted_incumbent"]["x"], dtype=np.float64)
            probe_prepared = rss._prepare_run(
                rss.build_parser().parse_args(
                    self._build_argv(root / "probe_eval", extra=alm_extra)
                )
            )
            probe_problem = sso.build_single_stage_problem(
                probe_prepared.packet,
                probe_prepared.args.equilibrium_path,
                probe_prepared.settings,
            )
            live_raw = probe_problem.evaluate_alm_raw(acc_x)
            live_eval = probe_problem.last_evaluation()
            live_resolved = constraint_table.resolve_rows(
                "single_stage",
                live_raw.row_names,
                {str(k): float(v) for k, v in live_raw.thresholds.items()},
            )
            self.assertAlmostEqual(
                float(zero_res["FINAL_OBJECTIVE_J"]), float(live_eval.value), places=10
            )
            np.testing.assert_allclose(
                np.asarray(zero_res["ALM_CONSTRAINT_SCALES"], dtype=np.float64),
                np.asarray(live_resolved.scales, dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
            )
            expected_hw_ok = bool(np.all(np.asarray(live_raw.hard_values, dtype=np.float64) <= 0.0))
            self.assertEqual(zero_res["HARDWARE_CONSTRAINTS_OK"], expected_hw_ok)
            self.assertEqual(zero_res["FINAL_FEASIBILITY_OK"], expected_hw_ok)

            # 2b. R11 Minor P72: verify scale recomputation on a CWS fixture whose constraint
            #     scales actually vary between alm.x and accepted_incumbent.x (--winding-surface-free-r0).
            cws_pkt = self._winding_packet(root)

            def _cws_argv(out_dir: Path, extra: list[str]) -> list[str]:
                return self._build_argv(out_dir, ["--allow-off-spec", *extra], packet=cws_pkt)

            free_extra = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0.0",
                "--hardware-search-mode",
                "warn",
                "--curvature-threshold",
                "8.0",
                "--winding-surface-free-r0",
                "--alm-max-outer-iters",
                "4",
                "--alm-inner-chunk-maxiter",
                "2",
                "--maxiter",
                "2",
            ]
            free_part = root / "free_r0_part"
            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_after_1
            ):
                with self.assertRaisesRegex(RuntimeError, "stop_after_1"):
                    rss.main(_cws_argv(free_part, extra=free_extra))
            free_ckpt = json.loads(
                (free_part / "solver_state_checkpoint.json").read_text(encoding="utf-8")
            )
            free_probe_prep = rss._prepare_run(
                rss.build_parser().parse_args(
                    _cws_argv(root / "free_probe", extra=free_extra)
                )
            )
            free_probe = sso.build_single_stage_problem(
                free_probe_prep.packet,
                free_probe_prep.args.equilibrium_path,
                free_probe_prep.settings,
            )
            r0_idx = next(
                idx for idx, name in enumerate(free_probe.dof_names) if "rc(0,0)" in name
            )
            bad_boundary = copy.deepcopy(free_ckpt)
            bad_boundary["alm"]["x"][r0_idx] = np.nextafter(5.0, 6.0)
            bad_path = _write_json_file(root / "bad_boundary.json", bad_boundary)
            with self.assertRaisesRegex(ValueError, "outside base_bounds"):
                rss.main(_cws_argv(
                    root / "bad_boundary", free_extra + ["--resume-solver-checkpoint", str(bad_path)]
                ))
            self.assertFalse((root / "bad_boundary").exists())
            free_ckpt["accepted_incumbent"]["x"][r0_idx] = (
                float(free_ckpt["accepted_incumbent"]["x"][r0_idx]) + 0.05
            )
            free_mixed_path = root / "free_mixed_ckpt.json"
            free_mixed_path.write_text(json.dumps(free_ckpt), encoding="utf-8")
            free_zero_out = root / "free_zero_out"
            self.assertEqual(
                rss.main(
                    _cws_argv(
                        free_zero_out,
                        extra=free_extra
                        + ["--resume-solver-checkpoint", str(free_mixed_path)],
                    )
                ),
                0,
            )
            free_zero_res = json.loads(
                (free_zero_out / "results.json").read_text(encoding="utf-8")
            )
            free_acc_x = np.asarray(free_ckpt["accepted_incumbent"]["x"], dtype=np.float64)
            free_live_raw = free_probe.evaluate_alm_raw(free_acc_x)
            free_live_resolved = constraint_table.resolve_rows(
                "single_stage",
                free_live_raw.row_names,
                {str(k): float(v) for k, v in free_live_raw.thresholds.items()},
            )
            stale_scales = np.asarray(free_ckpt["alm"]["constraint_scales"], dtype=np.float64)
            live_scales = np.asarray(free_live_resolved.scales, dtype=np.float64)
            self.assertFalse(np.allclose(stale_scales, live_scales, rtol=1e-6, atol=1e-6))
            np.testing.assert_allclose(
                np.asarray(free_zero_res["ALM_CONSTRAINT_SCALES"], dtype=np.float64),
                live_scales,
                rtol=1e-12,
                atol=1e-12,
            )

            # 3. Under --hardware-search-mode hard, tampering ONLY accepted_incumbent.x to a
            #    high-curvature state (while alm.x stays feasible) is refused BEFORE trace writes,
            #    and tampering nested alm.best_feasible.x to an infeasible state is also refused.
            hard_extra = [
                "--constraint-method",
                "alm",
                "--length-weight",
                "0.0",
                "--hardware-search-mode",
                "hard",
                "--curvature-threshold",
                "20.0",
                "--single-stage-qs-weight",
                "1.0",
                "--alm-max-outer",
                "4",
                "--alm-inner-chunk-maxiter",
                "1",
                "--maxiter",
                "20",
            ]
            hard_part = root / "hard_part"
            hard_calls = {"count": 0}

            def stop_hard_2(out_dir, chk):
                p = orig_write(out_dir, chk)
                hard_calls["count"] += 1
                if hard_calls["count"] == 2:
                    raise RuntimeError("stop_after_1")
                return p

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_hard_2
            ):
                with self.assertRaisesRegex(RuntimeError, "stop_after_1"):
                    rss.main(self._build_argv(hard_part, extra=hard_extra))
            hard_ckpt = json.loads(
                (hard_part / "solver_state_checkpoint.json").read_text(encoding="utf-8")
            )
            hard_trace = hard_part / "evaluation_trace.jsonl"
            trace_before = hard_trace.read_bytes()

            bad_acc = copy.deepcopy(hard_ckpt)
            bad_acc["accepted_incumbent"]["x"][8] = 0.1
            bad_acc_path = root / "bad_acc.json"
            bad_acc_path.write_text(json.dumps(bad_acc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "accepted_incumbent.x violates"):
                rss.main(
                    self._build_argv(
                        hard_part,
                        extra=hard_extra + ["--resume-solver-checkpoint", str(bad_acc_path)],
                    )
                )
            self.assertEqual(hard_trace.read_bytes(), trace_before)

            self.assertIsNotNone(hard_ckpt["alm"].get("best_feasible"))
            bad_nested_bf = copy.deepcopy(hard_ckpt)
            bad_nested_bf["alm"]["best_feasible"]["x"][8] = 0.1
            bad_bf_path = root / "bad_nested_bf.json"
            bad_bf_path.write_text(json.dumps(bad_nested_bf), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "alm.best_feasible.x violates"):
                rss.main(
                    self._build_argv(
                        hard_part,
                        extra=hard_extra
                        + ["--resume-solver-checkpoint", str(bad_bf_path)],
                    )
                )
            self.assertEqual(hard_trace.read_bytes(), trace_before)

            # 4. R10 Blocker F8: legitimate resumable checkpoint whose nested alm.best_feasible.x
            #    has a tiny normalized violation within feasibility_tol (e.g., 5e-7 <= 1e-6) must
            #    resume cleanly in both warn and hard modes.
            for mode in ("warn", "hard"):
                with self.subTest(tol_resume_mode=mode):
                    tol_extra = [
                        "--constraint-method",
                        "alm",
                        "--length-weight",
                        "0.0",
                        "--hardware-search-mode",
                        mode,
                        "--curvature-threshold",
                        "9.999995",
                        "--alm-max-outer-iters",
                        "4",
                        "--alm-inner-chunk-maxiter",
                        "1",
                        "--maxiter",
                        "20",
                    ]
                    tol_part = root / f"tol_part_{mode}"
                    tol_calls = {"count": 0}

                    def stop_tol_2(out_dir, chk):
                        p = orig_write(out_dir, chk)
                        tol_calls["count"] += 1
                        if (
                            chk.payload["resume_policy"]["resume_eligible"]
                            and chk.payload.get("best_feasible") is not None
                        ):
                            raise RuntimeError("stop_tol")
                        return p

                    with mock.patch.object(
                        alm_adapter, "write_alm_partial_state", side_effect=stop_tol_2
                    ):
                        with self.assertRaisesRegex(RuntimeError, "stop_tol"):
                            rss.main(self._build_argv(tol_part, extra=tol_extra))
                    tol_ckpt = json.loads(
                        (tol_part / "solver_state_checkpoint.json").read_text(encoding="utf-8")
                    )
                    self.assertTrue(tol_ckpt["alm"]["resume_policy"]["resume_eligible"])
                    self.assertIsNotNone(tol_ckpt["alm"].get("best_feasible"))
                    tol_resumed = root / f"tol_resumed_{mode}"
                    self.assertEqual(
                        rss.main(
                            self._build_argv(
                                tol_resumed,
                                extra=tol_extra
                                + [
                                    "--resume-solver-checkpoint",
                                    str(tol_part / "solver_state_checkpoint.json"),
                                ],
                            )
                        ),
                        0,
                    )

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_r12_sibling_cross_generation_and_input_error_guards(self):
        """R12 guards: cross-generation sibling history/budget/terminal/penalty checks and ValueError on malformed fields."""
        base_extra = [
            "--constraint-method",
            "alm",
            "--length-weight",
            "0.0",
            "--hardware-search-mode",
            "warn",
            "--alm-max-outer-iters",
            "4",
            "--alm-inner-chunk-maxiter",
            "2",
            "--maxiter",
            "4",
            "--curvature-threshold",
            "8.0",
        ]
        orig_write = alm_adapter.write_alm_partial_state
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Capture a real outer-2 primary with a genuine outer-1 sibling (crash window after outer 2).
            run_dir = root / "crash_outer2"
            calls = {"count": 0}

            def stop_before_outer2_sibling(out_dir, chk):
                calls["count"] += 1
                if int(chk.payload["resume_policy"]["completed_outer_iterations"]) == 2:
                    raise RuntimeError("crash_before_outer2_sibling")
                return orig_write(out_dir, chk)

            with mock.patch.object(
                alm_adapter, "write_alm_partial_state", side_effect=stop_before_outer2_sibling
            ):
                with self.assertRaisesRegex(RuntimeError, "crash_before_outer2_sibling"):
                    rss.main(self._build_argv(run_dir, extra=base_extra))

            primary_path = run_dir / "solver_state_checkpoint.json"
            sibling_path = run_dir / "alm_state.partial.json"
            primary_ckpt = json.loads(primary_path.read_text(encoding="utf-8"))
            sibling_alm = json.loads(sibling_path.read_text(encoding="utf-8"))
            self.assertEqual(
                int(primary_ckpt["alm"]["resume_policy"]["completed_outer_iterations"]), 2
            )
            self.assertEqual(
                int(sibling_alm["resume_policy"]["completed_outer_iterations"]), 1
            )

            # 1. Cross-generation Blocker: tampering primary's outer-1 history inner count
            #    and total_inner_iterations must be refused against the outer-1 sibling.
            tampered_dir = root / "tampered_cross_gen"
            tampered_dir.mkdir()
            (tampered_dir / "alm_state.partial.json").write_text(
                json.dumps(sibling_alm), encoding="utf-8"
            )
            tampered_primary = copy.deepcopy(primary_ckpt)
            orig_first_inner = int(tampered_primary["alm"]["history"][0]["inner_iterations"])
            self.assertGreaterEqual(orig_first_inner, 1)
            tampered_primary["alm"]["history"][0]["inner_iterations"] = orig_first_inner - 1
            tampered_primary["alm"]["resume_policy"]["total_inner_iterations"] = (
                int(tampered_primary["alm"]["resume_policy"]["total_inner_iterations"]) - 1
            )
            tampered_primary["remaining_inner_maxiter"] = (
                int(tampered_primary["remaining_inner_maxiter"]) + 1
            )
            tampered_ckpt_path = tampered_dir / "solver_state_checkpoint.json"
            tampered_ckpt_path.write_text(json.dumps(tampered_primary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlapping history disagrees"):
                rss.main(
                    self._build_argv(
                        root / "out_tampered_cross_gen",
                        extra=base_extra
                        + ["--resume-solver-checkpoint", str(tampered_ckpt_path)],
                    )
                )

            # 2. Backwards outer count (primary_outer < sibling_outer) must be refused.
            sib_total_inner = int(sibling_alm["resume_policy"]["total_inner_iterations"])
            backwards_dir = root / "backwards_outer"
            backwards_dir.mkdir()
            backwards_sib = copy.deepcopy(primary_ckpt["alm"])
            (backwards_dir / "alm_state.partial.json").write_text(
                json.dumps(backwards_sib), encoding="utf-8"
            )
            backwards_pri = copy.deepcopy(primary_ckpt)
            backwards_pri["alm"] = copy.deepcopy(sibling_alm)
            backwards_pri["remaining_inner_maxiter"] = max(
                0, int(backwards_pri["runtime_inner_maxiter"]) - sib_total_inner
            )
            backwards_path = backwards_dir / "solver_state_checkpoint.json"
            backwards_path.write_text(json.dumps(backwards_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "behind sibling"):
                rss.main(
                    self._build_argv(
                        root / "out_backwards",
                        extra=base_extra + ["--resume-solver-checkpoint", str(backwards_path)],
                    )
                )

            # 3. Same-outer terminal flip, penalty tamper, and missing sibling resume_policy refused.
            same_dir = root / "same_outer"
            same_dir.mkdir()
            term_sib = copy.deepcopy(sibling_alm)
            term_sib["resume_policy"]["resume_eligible"] = False
            term_sib["resume_policy"]["termination_reason"] = "converged"
            (same_dir / "alm_state.partial.json").write_text(
                json.dumps(term_sib), encoding="utf-8"
            )
            same_pri = copy.deepcopy(primary_ckpt)
            same_pri["alm"] = copy.deepcopy(sibling_alm)
            same_pri["remaining_inner_maxiter"] = max(
                0, int(same_pri["runtime_inner_maxiter"]) - sib_total_inner
            )
            same_path = same_dir / "solver_state_checkpoint.json"
            same_path.write_text(json.dumps(same_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with sibling"):
                rss.main(
                    self._build_argv(
                        root / "out_term_flip",
                        extra=base_extra + ["--resume-solver-checkpoint", str(same_path)],
                    )
                )

            pen_sib = copy.deepcopy(sibling_alm)
            pen_sib["penalty"] = float(sibling_alm["penalty"]) * 2.0
            (same_dir / "alm_state.partial.json").write_text(
                json.dumps(pen_sib), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "disagrees with sibling"):
                rss.main(
                    self._build_argv(
                        root / "out_pen_tamper",
                        extra=base_extra + ["--resume-solver-checkpoint", str(same_path)],
                    )
                )

            bad_sib = copy.deepcopy(sibling_alm)
            del bad_sib["resume_policy"]
            (same_dir / "alm_state.partial.json").write_text(
                json.dumps(bad_sib), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "missing a valid resume_policy"):
                rss.main(
                    self._build_argv(
                        root / "out_missing_rp",
                        extra=base_extra + ["--resume-solver-checkpoint", str(same_path)],
                    )
                )

            # 4. Input-error regressions: missing completed_outer_iterations and object in initial_x0
            #    must raise ValueError (not KeyError or TypeError).
            (same_dir / "alm_state.partial.json").write_text(
                json.dumps(sibling_alm), encoding="utf-8"
            )
            missing_outer_pri = copy.deepcopy(same_pri)
            del missing_outer_pri["alm"]["resume_policy"]["completed_outer_iterations"]
            missing_outer_path = same_dir / "missing_outer.json"
            missing_outer_path.write_text(json.dumps(missing_outer_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completed_outer_iterations"):
                rss.main(
                    self._build_argv(
                        root / "out_missing_outer",
                        extra=base_extra
                        + ["--resume-solver-checkpoint", str(missing_outer_path)],
                    )
                )

            obj_init_dir = root / "obj_init"
            obj_init_dir.mkdir()
            obj_init_pri = copy.deepcopy(primary_ckpt)
            obj_init_pri["alm"]["initial_x0"] = [{"bad": 1}] * len(
                obj_init_pri["alm"]["initial_x0"]
            )
            obj_init_path = obj_init_dir / "solver_state_checkpoint.json"
            obj_init_path.write_text(json.dumps(obj_init_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "alm.initial_x0 must hold real numbers"):
                rss.main(
                    self._build_argv(
                        root / "out_obj_init",
                        extra=base_extra + ["--resume-solver-checkpoint", str(obj_init_path)],
                    )
                )

            # 5. R13 guards: malformed cross-generation siblings (missing completed_action,
            #    missing x, negative penalty), same-gen bool/int conflation (True == 1),
            #    penalty/history mismatch, and terminal action resurrection all raise ValueError.
            malformed_sib_cases = [
                ("missing_completed_action", lambda s: s["resume_policy"].pop("completed_action")),
                ("missing_x", lambda s: s.pop("x")),
                ("negative_penalty", lambda s: s.__setitem__("penalty", -2.0)),
            ]
            for label, mutate_sib in malformed_sib_cases:
                with self.subTest(malformed_sibling=label):
                    mdir = root / f"malformed_sib_{label}"
                    mdir.mkdir()
                    bad_cross_sib = copy.deepcopy(sibling_alm)
                    mutate_sib(bad_cross_sib)
                    (mdir / "alm_state.partial.json").write_text(
                        json.dumps(bad_cross_sib), encoding="utf-8"
                    )
                    mckpt = mdir / "solver_state_checkpoint.json"
                    mckpt.write_text(json.dumps(primary_ckpt), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rss.main(
                            self._build_argv(
                                root / f"out_malformed_{label}",
                                extra=base_extra + ["--resume-solver-checkpoint", str(mckpt)],
                            )
                        )

            bool_dir = root / "same_gen_bool"
            bool_dir.mkdir()
            bool_sib = copy.deepcopy(sibling_alm)
            bool_sib["history"][0]["outer_iteration"] = True
            (bool_dir / "alm_state.partial.json").write_text(
                json.dumps(bool_sib), encoding="utf-8"
            )
            bool_ckpt = bool_dir / "solver_state_checkpoint.json"
            bool_ckpt.write_text(json.dumps(same_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with sibling"):
                rss.main(
                    self._build_argv(
                        root / "out_same_bool",
                        extra=base_extra + ["--resume-solver-checkpoint", str(bool_ckpt)],
                    )
                )

            pen_dir = root / "pen_mismatch"
            pen_dir.mkdir()
            pen_pri = copy.deepcopy(primary_ckpt)
            pen_pri["alm"]["penalty"] = 20.0
            pen_ckpt = pen_dir / "solver_state_checkpoint.json"
            pen_ckpt.write_text(json.dumps(pen_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with history"):
                rss.main(
                    self._build_argv(
                        root / "out_pen_mismatch",
                        extra=base_extra + ["--resume-solver-checkpoint", str(pen_ckpt)],
                    )
                )

            resurrect_dir = root / "resurrect_term"
            resurrect_dir.mkdir()
            resurrect_pri = copy.deepcopy(same_pri)
            resurrect_pri["alm"]["resume_policy"]["completed_action"] = "process_budget_exhausted"
            resurrect_pri["alm"]["history"][-1]["action"] = "process_budget_exhausted"
            resurrect_ckpt = resurrect_dir / "solver_state_checkpoint.json"
            resurrect_ckpt.write_text(json.dumps(resurrect_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not a resumable non-terminal outer action"):
                rss.main(
                    self._build_argv(
                        root / "out_resurrect_term",
                        extra=base_extra + ["--resume-solver-checkpoint", str(resurrect_ckpt)],
                    )
                )

            # 6. R14 guards: resumable cross-generation sibling with tampered action, penalty,
            #    trust_radius, or negative constraint scale must be refused before trace writes.
            resumable_sib_tampers = [
                (
                    "sib_action",
                    lambda s: (
                        s["resume_policy"].__setitem__("completed_action", "process_budget_exhausted"),
                        s["history"][-1].__setitem__("action", "process_budget_exhausted"),
                    ),
                ),
                ("sib_penalty", lambda s: s.__setitem__("penalty", 2.0)),
                ("sib_trust_radius", lambda s: s.__setitem__("trust_radius", 0.5)),
                (
                    "sib_neg_scale",
                    lambda s: s["constraint_scales"].__setitem__(0, -1.0),
                ),
                (
                    "sib_pos_scale_mismatch",
                    lambda s: s["constraint_scales"].__setitem__(
                        0, float(s["constraint_scales"][0]) * 2.0
                    ),
                ),
            ]
            for label, mutate_sib in resumable_sib_tampers:
                with self.subTest(resumable_sibling_tamper=label):
                    rdir = root / f"res_sib_{label}"
                    rdir.mkdir()
                    bad_rsib = copy.deepcopy(sibling_alm)
                    mutate_sib(bad_rsib)
                    (rdir / "alm_state.partial.json").write_text(
                        json.dumps(bad_rsib), encoding="utf-8"
                    )
                    rckpt = rdir / "solver_state_checkpoint.json"
                    rckpt.write_text(json.dumps(primary_ckpt), encoding="utf-8")
                    out_rsib = root / f"out_res_sib_{label}"
                    with self.assertRaises(ValueError):
                        rss.main(
                            self._build_argv(
                                out_rsib,
                                extra=base_extra + ["--resume-solver-checkpoint", str(rckpt)],
                            )
                        )
                    self.assertFalse((out_rsib / "evaluation_trace.jsonl").exists())

            # 7. R15 B1: total_inner_iterations exceeding runtime_inner_maxiter (5 > 4) refused.
            over_budget_dir = root / "over_budget"
            over_budget_dir.mkdir()
            over_pri = copy.deepcopy(primary_ckpt)
            over_pri["alm"]["history"][-1]["inner_iterations"] = (
                int(over_pri["alm"]["history"][-1]["inner_iterations"]) + 1
            )
            over_pri["alm"]["resume_policy"]["total_inner_iterations"] = (
                int(over_pri["alm"]["resume_policy"]["total_inner_iterations"]) + 1
            )
            over_pri["remaining_inner_maxiter"] = 0
            over_ckpt = over_budget_dir / "solver_state_checkpoint.json"
            over_ckpt.write_text(json.dumps(over_pri), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds runtime_inner_maxiter"):
                rss.main(
                    self._build_argv(
                        root / "out_over_budget",
                        extra=base_extra + ["--resume-solver-checkpoint", str(over_ckpt)],
                    )
                )


if __name__ == "__main__":
    unittest.main()
