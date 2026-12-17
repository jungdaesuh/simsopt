"""Single-stage settings, problem, ALM rows, counters and keep-out wiring."""

import argparse
import copy
import dataclasses
import math
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import simsoptpp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
import coil_terms  # noqa: E402
import constraint_table  # noqa: E402
import handoff  # noqa: E402
import keepout  # noqa: E402
import schema  # noqa: E402
import single_stage_objectives as sso  # noqa: E402
from simsopt._core.optimizable import load  # noqa: E402
from simsopt.configs import get_data  # noqa: E402
from simsopt.field import BiotSavart, Coil, Current, coils_via_symmetries  # noqa: E402
from simsopt.geo import (  # noqa: E402
    CurveLength,
    RotatedCurve,
    SurfaceRZFourier,
    SurfaceXYZTensorFourier,
    Volume,
)
from simsopt.geo.boozersurface import BoozerSurface  # noqa: E402
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402
from simsopt.geo.signed_constraints import (  # noqa: E402
    smooth_min_curve_self_signed_constraint,
)
from simsopt.geo.surfaceobjectives import BoozerResidual  # noqa: E402

WOUT = Path(__file__).resolve().parents[1] / "test_files" / "wout_LandremanPaul2021_QA_lowres.nc"


def _spec(**overrides):
    values = {
        "tf_current_hard_limit_a": 1000.0,
        "banana_current_hard_limit_a": 1000.0,
        "coil_length_target_m": 2.0,
        "coil_length_hard_limit_m": 3.0,
        "coil_length_min_fraction": 0.5,
        "coil_coil_min_dist_m": 0.5,
        "coil_plasma_min_dist_m": 0.1,
        "channel_width_binormal_m": 0.4,
        "channel_depth_normal_m": 0.2,
        "channel_inner_radius_margin_m": 0.25,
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
        "tf_coil_count": 16,
        "tf_coil_major_radius_m": 4.0,
        "tf_coil_minor_radius_m": 1.0,
        "winding_surface_major_radius_m": 2.8,
        "winding_minor_radius_m": 0.8,
        "winding_surface_major_radius_min_m": 2.5,
        "winding_surface_major_radius_max_m": 3.5,
        "winding_minor_radius_min_m": 0.5,
        "winding_minor_radius_max_m": 1.0,
        "target_lcfs_search_min_major_radius_m": 2.0,
        "target_lcfs_search_step_m": 0.5,
        "tf_current_default_a": -1000.0,
        "banana_current_default_a": 1000.0,
        "volume_target_m3": 2.0,
        "toroidal_flux_s": 0.5,
        "pack_width_binormal_m": 0.3,
        "pack_depth_normal_m": 0.2,
    }
    values.update(overrides)
    return constraint_table.DeviceSpec(**values)


def _curve(R, phi, a=1.0, b=1.0, z0=0.0, quad=16):
    curve = CurveXYZFourier(quad, 1)
    c, s = math.cos(phi), math.sin(phi)
    curve.x = np.array(
        [R * c, 0.0, -a * s, R * s, 0.0, a * c, z0, b, 0.0]
    )
    return curve


def _base_objects():
    field = BiotSavart(
        [
            Coil(_curve(4.0, 0.0), Current(1.0)),
            Coil(_curve(3.2, math.pi / 2.0, a=0.4, b=0.2, z0=0.1), Current(0.1)),
        ]
    )
    phis = np.linspace(0.0, 1.0, 8, endpoint=False)
    thetas = np.linspace(0.0, 1.0, 8, endpoint=False)
    rz = SurfaceRZFourier(
        nfp=1, stellsym=True, mpol=1, ntor=0, quadpoints_phi=phis, quadpoints_theta=thetas
    )
    rz.set_rc(0, 0, 3.0)
    rz.set_rc(1, 0, 0.5)
    rz.set_zs(1, 0, 0.5)
    surface = SurfaceXYZTensorFourier(
        mpol=2, ntor=0, stellsym=True, nfp=1, quadpoints_phi=phis, quadpoints_theta=thetas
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
    return field, boozer, result


def _fields():
    return handoff.ResumePacketFields(
        tf_current_A=1.0,
        major_radius_m=3.0,
        toroidal_flux_s=0.5,
        banana_surf_radius_m=0.5,
        order=1,
        banana_init_current_A=0.1,
        flip_banana=False,
        coil_groups=handoff.CoilGroups(tf=(0, 1), banana=(1, 1)),
        winding_major_radius_m=3.0,
        winding_minor_radius_m=0.5,
        winding_r0_coefficient_m=3.0,
        wout_path=WOUT,
        cc_threshold_m=0.5,
        curvature_threshold_inv_m=4.0,
    )


def _args(**overrides):
    values = dict(
        allow_off_spec=False,
        nphi=8,
        ntheta=8,
        mpol=2,
        ntor=0,
        vol_target=2.0,
        constraint_weight=100.0,
        iota_target=None,
        boozer_stage="initial",
        boozer_chord_newton_warmstart=False,
        offgrid_flux_surface_max_bn_over_b=1.0e-2,
        banana_surf_radius=None,
        banana_surf_major_radius=3.0,
        winding_surface_free_mpol=0,
        winding_surface_free_ntor=0,
        winding_surface_free_r0=False,
        winding_surface_free_minor=False,
        lcfs_constraint_mode="centered",
        cc_dist=0.5,
        cs_dist=0.5,
        curvature_threshold=4.0,
        length_target=2.0,
        single_stage_poloidal_threshold_rad=0.5,
        single_stage_width_min_threshold=0.2,
        single_stage_width_max_threshold=1.0,
        banana_current_max_A=1000.0,
        single_stage_hold_banana_current=False,
        res_weight=1000.0,
        iotas_weight=100.0,
        length_weight=1.0,
        cc_weight=100.0,
        cs_weight=1.0,
        curvature_weight=0.1,
        curvature_p_norm=4,
        single_stage_self_envelope_weight=1.0,
        single_stage_poloidal_weight=1.0,
        single_stage_width_weight=1.0,
        single_stage_selfint_weight=1.0,
        single_stage_qs_weight=1.0,
        hardware_keepout_weight=1000.0,
        vessel_keepout_weight=1000.0,
        vessel_keepout_clearance=None,
        hardware_keepout_backend="none",
        hardware_keepout_json=None,
        hardware_keepout_sdf_manifest=None,
        hardware_keepout_glb=None,
        hardware_keepout_sdf_clearance_policy="validated",
        hardware_keepout_agreement_file=None,
        hardware_keepout_required_clearance_mm=None,
        alm_distance_smoothing=0.05,
        alm_curvature_smoothing=0.05,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _settings(packet, keepout_loaded=None, device=None, **overrides):
    return sso.single_stage_settings_from_args(
        _args(**overrides),
        packet,
        keepout_loaded,
        device=_spec() if device is None else device,
    )


def _real_spec(**overrides):
    values = {
        "tf_current_hard_limit_a": 1.0e6,
        "banana_current_hard_limit_a": 1.0e6,
        "coil_length_target_m": 4.0,
        "coil_length_hard_limit_m": 6.0,
        "winding_surface_major_radius_m": 3.0,
        "winding_minor_radius_m": 0.6,
    }
    values.update(overrides)
    return _spec(**values)


def _real_args(volume, **overrides):
    values = dict(
        nphi=12,
        ntheta=12,
        mpol=3,
        ntor=3,
        vol_target=volume,
        banana_surf_major_radius=3.0,
        length_target=4.0,
        banana_current_max_A=1.0e6,
    )
    values.update(overrides)
    return _args(**values)


def _real_packet(directory, *, banana_symmetry=False):
    """A public NCSX field (oriented to uniform TF current) plus synthetic CWS banana coil(s)."""
    _base_curves, base_currents, ma, nfp, ncsx = get_data(
        "ncsx", coil_order=8, points_per_period=6
    )
    mean_tf_current = float(np.mean([abs(c.get_value()) for c in base_currents]))
    tf_coils = []
    for coil in ncsx.coils:
        pts = coil.curve.gamma()
        if coil.current.get_value() < 0.0:
            pts = pts[::-1]
        curve = CurveXYZFourier(pts.shape[0], 8)
        curve.least_squares_fit(pts)
        tf_coils.append(Coil(curve, Current(mean_tf_current)))
    G0 = simsoptpp.MU0 * len(tf_coils) * mean_tf_current
    winding = SurfaceRZFourier(nfp=1, stellsym=True, mpol=1, ntor=0)
    winding.set_rc(0, 0, 3.0)
    winding.set_rc(1, 0, 0.6)
    winding.set_zs(1, 0, 0.6)
    winding.fix_all()
    master = CurveCWSFourierCPP(24, 3, winding, G=1, H=0)
    master.x = np.array(
        [0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    if banana_symmetry:
        banana_coils = coils_via_symmetries(
            [master], [Current(2.0e5)], 2, True
        )
    else:
        banana_coils = [Coil(master, Current(2.0e5))]
    field = BiotSavart(tf_coils + banana_coils)
    field.fix_all()
    master.local_unfix_all()
    banana_coils[0].current.local_unfix_all()
    surface = SurfaceXYZTensorFourier(
        mpol=3,
        ntor=3,
        stellsym=True,
        nfp=nfp,
        quadpoints_phi=np.linspace(0.0, 1.0 / nfp, 12, endpoint=False),
        quadpoints_theta=np.linspace(0.0, 1.0, 12, endpoint=False),
    )
    surface.fit_to_curve(ma, 0.1, flip_theta=False)
    volume = Volume(surface)
    boozer = BoozerSurface(
        field,
        surface,
        volume,
        volume.J(),
        constraint_weight=100.0,
        options={"verbose": False},
    )
    result = boozer.run_code(-0.406, G=G0)
    if not result["success"]:
        raise RuntimeError("the NCSX packet surface did not solve")
    fields = handoff.ResumePacketFields(
        tf_current_A=mean_tf_current,
        major_radius_m=1.4714,
        toroidal_flux_s=0.5,
        banana_surf_radius_m=0.6,
        order=3,
        banana_init_current_A=2.0e5,
        flip_banana=False,
        coil_groups=handoff.CoilGroups(
            tf=(0, len(tf_coils)),
            banana=(len(tf_coils), len(banana_coils)),
        ),
        winding_major_radius_m=3.0,
        winding_minor_radius_m=0.6,
        winding_r0_coefficient_m=3.0,
        wout_path=WOUT,
        cc_threshold_m=0.5,
        curvature_threshold_inv_m=4.0,
    )
    packet = handoff.write_resume_packet(
        directory,
        biot_savart=field,
        boozer_surface=boozer,
        iota=float(result["iota"]),
        G=float(result["G"]),
        fields=fields,
        stem="seed",
        device=_real_spec(),
    )
    return packet, float(volume.J())


class SingleStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        directory = Path(cls._directory.name)
        field, boozer, result = _base_objects()
        cls.packet = handoff.write_resume_packet(
            directory,
            biot_savart=field,
            boozer_surface=boozer,
            iota=float(result["iota"]),
            G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
            fields=_fields(),
            stem="seed",
            device=_spec(),
        )

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def _problem(self, **overrides):
        settings = _settings(self.packet, **overrides)
        return sso.build_single_stage_problem(self.packet, WOUT, settings), settings

    def test_settings_defaults_and_device_resolution(self):
        settings = _settings(self.packet)
        spec = _spec()
        self.assertEqual(settings.nphi, 8)
        self.assertEqual(settings.ntheta, 8)
        self.assertEqual(settings.mpol, 2)
        self.assertEqual(settings.ntor, 0)
        self.assertEqual(settings.vol_target, spec.volume_target_m3)
        self.assertEqual(settings.banana_surf_major_radius_m, 3.0)
        resolved = _settings(self.packet, banana_surf_major_radius=None)
        self.assertEqual(resolved.banana_surf_major_radius_m, spec.winding_surface_major_radius_m)
        self.assertEqual(settings.thresholds["coil_coil_spacing"], spec.coil_coil_min_dist_m)
        self.assertEqual(settings.thresholds["coil_surface_spacing"], 0.5)
        self.assertEqual(settings.thresholds["max_curvature"], 4.0)
        self.assertEqual(settings.thresholds["coil_length_upper_bound"], 2.0)
        self.assertEqual(settings.thresholds["coil_length_min"], 1.0)
        self.assertEqual(
            settings.thresholds["poloidal_extent"], spec.poloidal_extent_half_width_rad
        )
        self.assertEqual(settings.thresholds["width_min"], spec.width_min_m)
        self.assertEqual(settings.thresholds["width_max"], spec.width_max_m)
        self.assertEqual(
            settings.thresholds["self_intersect"], spec.single_filament_min_bend_radius_m
        )
        self.assertEqual(settings.thresholds["banana_current_upper_bound"], 1000.0)
        self.assertEqual(
            settings.vessel_keepout_clearance_m, spec.hardware_keepout_safety_margin_m
        )
        self.assertEqual(set(settings.weights), set(sso._TERM_NAMES))
        self.assertEqual(settings.iota_target, self.packet.iota)
        with self.assertRaises(ValueError):
            sso.single_stage_settings_from_args(_args(), self.packet, None, device=None)

    def test_settings_device_missing_field_names_flag(self):
        fields = tuple(
            name
            for name in constraint_table.DEVICE_SPEC_FIELDS
            if name != "coil_coil_min_dist_m"
        )
        with mock.patch.object(constraint_table, "DEVICE_SPEC_FIELDS", fields):
            with self.assertRaisesRegex(ValueError, "--device-spec"):
                _settings(self.packet, cc_dist=None)

    def test_settings_flag_rules(self):
        cases = {
            "nphi": {"nphi": 7},
            "ntheta": {"ntheta": 4097},
            "mpol": {"mpol": 0},
            "ntor": {"ntor": 65},
            "vol_target": {"vol_target": 0.0},
            "constraint_weight": {"constraint_weight": 0.0},
            "iota_target": {"iota_target": 0.0},
            "boozer_stage": {"boozer_stage": "middle"},
            "offgrid": {"offgrid_flux_surface_max_bn_over_b": 0.0},
            "offgrid_high": {"offgrid_flux_surface_max_bn_over_b": 2.0},
            "banana_surf_radius": {"banana_surf_radius": 0.6},
            "winding_mpol": {"winding_surface_free_mpol": 17},
            "lcfs_mode": {"lcfs_constraint_mode": "other"},
            "cc_dist": {"cc_dist": 0.0},
            "cs_dist": {"cs_dist": 0.0},
            "curvature": {"curvature_threshold": 0.0},
            "length": {"length_target": 0.0},
            "length_high": {"length_target": 4.0},
            "poloidal": {"single_stage_poloidal_threshold_rad": 0.0},
            "width_min": {"single_stage_width_min_threshold": -1.0},
            "width_order": {
                "single_stage_width_min_threshold": 2.0,
                "single_stage_width_max_threshold": 1.0,
            },
            "banana_current": {"banana_current_max_A": 2000.0},
            "res_weight": {"res_weight": -1.0},
            "curvature_p": {"curvature_p_norm": 0},
            "self_weight": {"single_stage_self_envelope_weight": -1.0},
            "allow_off_spec": {"allow_off_spec": 0},
        }
        for name, overrides in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    _settings(self.packet, **overrides)
        allowed = _settings(self.packet, allow_off_spec=True, banana_current_max_A=2000.0)
        self.assertEqual(allowed.banana_current_max_A, 2000.0)
        missing = _args()
        del missing.nphi
        with self.assertRaisesRegex(ValueError, "--nphi"):
            sso.single_stage_settings_from_args(
                missing, self.packet, None, device=_spec()
            )
        missing = _args()
        del missing.cc_weight
        with self.assertRaisesRegex(ValueError, "--cc-weight"):
            sso.single_stage_settings_from_args(
                missing, self.packet, None, device=_spec()
            )

    def test_row_names_centered_and_edge_envelope(self):
        problem, settings = self._problem()
        expected = tuple(
            name
            for name in constraint_table.STAGE_ROWS["single_stage"]
            if name != "hardware_keepout"
            and name not in ("lcfs_outboard_edge", "lcfs_inboard_edge")
        )
        self.assertEqual(problem.alm_row_names(), expected)
        self.assertNotIn("hardware_keepout", problem.alm_row_names())
        self.assertIn("lcfs_major_radius", problem.alm_row_names())
        edge_settings = dataclasses.replace(settings, lcfs_constraint_mode="edge_envelope")
        edge = sso.build_single_stage_problem(self.packet, WOUT, edge_settings)
        self.assertIn("lcfs_outboard_edge", edge.alm_row_names())
        self.assertIn("lcfs_inboard_edge", edge.alm_row_names())
        self.assertNotIn("lcfs_major_radius", edge.alm_row_names())
        self.assertIn("lcfs_minor_radius", edge.alm_row_names())

    @unittest.skipUnless(
        alm_adapter.alm_core_available(),
        "requires optional simsopt-alm package",
    )
    def test_equal_relative_breach_of_curvature_and_spacing(self):
        curvature_threshold = 4.0
        spacing_threshold = 0.5
        raw = alm_adapter.RawEvaluation(
            base_value=0.0,
            base_grad=np.zeros(3),
            row_names=("coil_coil_spacing", "max_curvature"),
            values=np.array(
                [0.1 * spacing_threshold, 0.1 * curvature_threshold]
            ),
            grads=np.zeros((2, 3)),
            hard_values=np.array(
                [0.1 * spacing_threshold, 0.1 * curvature_threshold]
            ),
            dual_update_values=np.array(
                [0.1 * spacing_threshold, 0.1 * curvature_threshold]
            ),
            thresholds={
                "max_curvature": curvature_threshold,
                "coil_coil_spacing": spacing_threshold,
            },
            rejected=False,
            diagnostics={},
        )
        terms = alm_adapter.augmented_terms(
            raw, "single_stage", np.zeros(2), 1.0
        )
        self.assertAlmostEqual(float(terms.normalized_values[0]), 0.1)
        self.assertAlmostEqual(float(terms.normalized_values[1]), 0.1)
        self.assertAlmostEqual(
            float(terms.term_by_row[0]), float(terms.term_by_row[1]), places=10
        )

    def test_failed_surface_solve(self):
        problem, _settings_value = self._problem()
        entry_dofs = problem.boozer_surface.surface.get_dofs().copy()
        entry_res = dict(problem.boozer_surface.res)
        entry_need = problem.boozer_surface.need_to_run_code
        x = problem.x.copy()
        x[0] += 1.0e-3
        with mock.patch.object(
            problem.boozer_surface, "run_code", return_value={"success": False}
        ):
            value, gradient = problem.value_and_grad(x)
            raw = problem.evaluate_alm_raw(x)
        self.assertTrue(math.isnan(value))
        self.assertTrue(np.all(np.isnan(gradient)))
        self.assertFalse(problem.last_surface_solve.success)
        self.assertTrue(raw.rejected)
        self.assertTrue(np.all(np.isnan(raw.values)))
        self.assertTrue(np.array_equal(problem.boozer_surface.surface.get_dofs(), entry_dofs))
        self.assertEqual(problem.boozer_surface.need_to_run_code, entry_need)
        self.assertEqual(problem.boozer_surface.res["iota"], entry_res["iota"])
        self.assertEqual(problem.boozer_surface.res["G"], entry_res["G"])

    def test_chord_newton_counter_deltas(self):
        warm_problem, warm_settings = self._problem(boozer_chord_newton_warmstart=True)
        self.assertTrue(warm_problem.boozer_surface.options["chord_newton_warmstart"])
        self.assertEqual(warm_problem.boozer_surface.boozer_type, "ls")
        warm_problem.value_and_grad(warm_problem.x)
        report = warm_problem.last_surface_solve
        self.assertTrue(report.success)
        self.assertEqual(report.chord_hits + report.lbfgs_fallbacks, 1)
        self.assertEqual(report.lbfgs_fallbacks, sum(report.abort_reasons.values()))
        cold_problem, _cold_settings = self._problem(boozer_chord_newton_warmstart=False)
        cold_problem.value_and_grad(cold_problem.x)
        cold = cold_problem.last_surface_solve
        self.assertEqual(cold.chord_hits, 0)
        self.assertEqual(cold.lbfgs_fallbacks, 0)
        self.assertEqual(sum(cold.abort_reasons.values()), 0)

    def test_snapshot_restore_after_rejected_trials(self):
        problem, _settings_value = self._problem()
        x0 = problem.x.copy()
        value, gradient = problem.value_and_grad(x0)
        snapshot = problem.snapshot()
        x_hash = snapshot.x.tobytes()
        surface_hash = snapshot.solve.surface_dofs.tobytes()
        perturbed = x0 + 1.0e-4 * np.arange(x0.size)
        with mock.patch.object(
            problem.boozer_surface, "run_code", return_value={"success": False}
        ):
            problem.evaluate_alm_raw(perturbed)
            problem.evaluate_alm_raw(perturbed + 1.0e-5)
        self.assertEqual(snapshot.x.tobytes(), x_hash)
        self.assertEqual(snapshot.solve.surface_dofs.tobytes(), surface_hash)
        problem.restore(snapshot)
        value_again, gradient_again = problem.value_and_grad(snapshot.x)
        self.assertEqual(value, value_again)
        self.assertTrue(np.array_equal(gradient, gradient_again))

    def test_offgrid_gate(self):
        problem, _settings_value = self._problem()
        high = sso.offgrid_flux_surface_gate(problem, 1.0)
        self.assertTrue(high.passed)
        self.assertTrue(math.isfinite(high.max_bn_over_b))
        if high.max_bn_over_b > 0.0:
            low = sso.offgrid_flux_surface_gate(problem, high.max_bn_over_b / 2.0)
            self.assertFalse(low.passed)
        else:
            low = sso.offgrid_flux_surface_gate(problem, 1.0e-12)
            self.assertTrue(low.passed)

    def test_hard_spacing_values_match_diagnostics(self):
        problem, _settings_value = self._problem()
        raw = problem.evaluate_alm_raw(problem.x)
        rows = problem.alm_row_names()
        for row, key in (
            ("coil_coil_spacing", "coil_coil_spacing_hard_signed_m"),
            ("coil_surface_spacing", "coil_surface_spacing_hard_signed_m"),
            ("max_curvature", "max_curvature_hard_signed_inv_m"),
        ):
            with self.subTest(row=row):
                index = rows.index(row)
                self.assertEqual(raw.hard_values[index], raw.diagnostics[key])

    def test_width_uses_unprojected_ellipse_width(self):
        with mock.patch.object(
            coil_terms,
            "ProjectedEllipseWidth",
            side_effect=AssertionError("single stage must use EllipseWidth"),
        ):
            problem, _settings_value = self._problem(
                single_stage_width_weight=1.0
            )
            problem.evaluate_alm_raw(problem.x)
        self.assertIsInstance(
            problem._terms["width"].objective,
            sso.Optimizable,
        )

    def test_self_intersect_row_uses_order_skip_and_arc_mask(self):
        surface = SurfaceRZFourier(nfp=1, stellsym=True, mpol=1, ntor=0)
        surface.set_rc(0, 0, 2.0)
        surface.set_rc(1, 0, 1.0)
        surface.set_zs(1, 0, 1.0)
        surface.fix_all()
        curve = CurveCWSFourierCPP(64, 3, surface, G=0, H=0)
        curve.x = np.concatenate(
            (
                np.zeros(4),
                np.array([0.2, 0.0, 0.0]),
                np.array([0.5, 0.2, 0.0, 0.0]),
                np.zeros(3),
            )
        )
        self.assertEqual(coil_terms.self_intersect_neighbor_skip(curve), 4)
        smooth, _gradient, hard = sso._self_intersect_signed_row(
            curve, 0.5, 0.05, curve
        )
        self.assertLessEqual(smooth, 0.0)
        self.assertLessEqual(hard, 0.0)
        old_smooth, _old_gradient, old_hard = smooth_min_curve_self_signed_constraint(
            curve, 0.5, 3, 0.05, curve
        )
        self.assertGreater(old_smooth, 0.0)
        self.assertGreater(old_hard, 0.0)

    def test_self_intersection_check_is_fail_closed(self):
        problem, _settings_value = self._problem()
        surface = problem.boozer_surface.surface
        with mock.patch.object(
            surface,
            "is_self_intersecting",
            side_effect=RuntimeError("This surface 'goes back' on itself."),
        ):
            value, gradient = problem.value_and_grad(problem.x)
        self.assertTrue(math.isnan(value))
        self.assertTrue(np.all(np.isnan(gradient)))
        self.assertFalse(problem.last_surface_solve.success)
        self.assertTrue(problem.last_surface_solve.self_intersecting)
        with mock.patch.object(
            surface,
            "is_self_intersecting",
            side_effect=RuntimeError(
                "is_self_intersecting requires the ground package"
            ),
        ):
            with self.assertRaises(RuntimeError):
                problem.value_and_grad(problem.x)

    def test_vessel_band_row_only_with_positive_weight(self):
        zero_problem, _settings_value = self._problem(vessel_keepout_weight=0.0)
        self.assertNotIn("vessel_wall_band", zero_problem.alm_row_names())
        self.assertIsNone(zero_problem._terms["vessel_keepout"].objective)
        positive_problem, _settings_value = self._problem(vessel_keepout_weight=1.0)
        self.assertIn("vessel_wall_band", positive_problem.alm_row_names())
        self.assertIsNotNone(positive_problem._terms["vessel_keepout"].objective)

    def test_snapshot_restore_with_chord_newton_warmstart(self):
        problem, _settings_value = self._problem(boozer_chord_newton_warmstart=True)
        x0 = problem.x.copy()
        problem.value_and_grad(x0)
        value, gradient = problem.value_and_grad(x0)
        snapshot = problem.snapshot()
        live_res = problem.boozer_surface.res
        self.assertIsNot(snapshot.solve.res, live_res)
        for key, entry in snapshot.solve.res.items():
            if isinstance(entry, np.ndarray):
                self.assertFalse(np.shares_memory(entry, live_res[key]), key)
        for snap_factor, live_factor in zip(
            snapshot.solve.res["PLU"], live_res["PLU"]
        ):
            self.assertFalse(np.shares_memory(snap_factor, live_factor))
        self.assertEqual(
            len(snapshot.solve.chord_cache),
            len(problem.boozer_surface._chord_cache),
        )
        perturbed = x0 + 1.0e-2 * np.arange(x0.size)
        problem.value_and_grad(perturbed)
        self.assertNotEqual(
            [entry.x.tobytes() for entry in problem.boozer_surface._chord_cache],
            [entry.x.tobytes() for entry in snapshot.solve.chord_cache],
        )
        problem.restore(snapshot)
        restored = problem.boozer_surface._chord_cache
        self.assertEqual(len(restored), len(snapshot.solve.chord_cache))
        for expected, actual in zip(snapshot.solve.chord_cache, restored):
            self.assertEqual(expected.key, actual.key)
            self.assertTrue(np.array_equal(expected.x, actual.x))
            self.assertTrue(np.array_equal(expected.coil_dofs, actual.coil_dofs))
            for expected_factor, actual_factor in zip(expected.PLU, actual.PLU):
                self.assertTrue(np.array_equal(expected_factor, actual_factor))
        value_again, gradient_again = problem.value_and_grad(snapshot.x)
        self.assertEqual(value, value_again)
        self.assertTrue(np.array_equal(gradient, gradient_again))

    def test_valid_input_contract_keeps_dofs(self):
        problem, _settings_value = self._problem()
        before = problem.x.copy()
        invalid = [
            np.zeros(0),
            np.zeros((2, 2)),
            np.array([True] * len(before)),
            np.array([1.0 + 1.0j] * len(before)),
            np.array([math.nan] * len(before)),
        ]
        for value in invalid:
            with self.subTest(shape=np.shape(value)):
                with self.assertRaises(ValueError):
                    problem.value_and_grad(value)
                self.assertTrue(np.array_equal(problem.x, before))
                with self.assertRaises(ValueError):
                    problem.evaluate_alm_raw(value)
                self.assertTrue(np.array_equal(problem.x, before))
        with self.assertRaises(ValueError):
            sso.build_single_stage_problem(self.packet, Path("missing-equilibrium"), _settings(self.packet))
        with self.assertRaises(ValueError):
            dataclasses.replace(_settings(self.packet), nphi=0)
        with self.assertRaises(ValueError):
            sso.offgrid_flux_surface_gate(problem, 0.0)

    def test_settings_dataclass_round_trips(self):
        settings = _settings(self.packet)
        for value in (settings, sso.SurfaceSolveReport(True, 1, 0.0, False, 0, 0, {}), sso.OffgridGateResult(True, 0.0)):
            with self.subTest(value=type(value).__name__):
                self.assertEqual(pickle.loads(pickle.dumps(value)), value)
                self.assertEqual(copy.deepcopy(value), value)
                dataclasses.asdict(value)


class RealFieldTests(unittest.TestCase):
    """Test 15/19 surface-adjoint checks on a well-determined Boozer fixture."""

    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.packet, cls.volume = _real_packet(Path(cls._directory.name))
        cls._centered_settings = sso.single_stage_settings_from_args(
            _real_args(cls.volume, iota_target=cls.packet.iota + 0.05),
            cls.packet,
            None,
            device=_real_spec(),
        )
        cls.centered_problem = sso.build_single_stage_problem(
            cls.packet, WOUT, cls._centered_settings
        )
        cls.centered_problem.value_and_grad(cls.centered_problem.x)
        cls._centered_snapshot = cls.centered_problem.snapshot()

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def setUp(self):
        self.centered_problem.restore(self._centered_snapshot)

    def _problem(self, **overrides):
        settings = sso.single_stage_settings_from_args(
            _real_args(self.volume, **overrides),
            self.packet,
            None,
            device=_real_spec(),
        )
        return sso.build_single_stage_problem(self.packet, WOUT, settings), settings

    def _taylor_every_row(self, problem):
        x0 = problem.x.copy()
        _value, gradient = problem.value_and_grad(x0)
        raw = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw.rejected)
        self.assertTrue(np.all(np.isfinite(gradient)))
        direction = np.random.default_rng(23).normal(size=x0.size)
        direction /= np.linalg.norm(direction)
        value_errors = []
        base_errors = []
        row_errors = [[] for _ in problem.alm_row_names()]

        def relative_error(finite_difference, analytic):
            scale = abs(finite_difference)
            if scale == 0.0:
                self.assertEqual(analytic, 0.0)
                return abs(finite_difference - analytic)
            return abs(finite_difference - analytic) / scale

        for step in (2.5e-5, 1.25e-5, 6.25e-6):
            plus_x = x0 + step * direction
            minus_x = x0 - step * direction
            displacement = plus_x - minus_x
            displacement_norm = float(np.linalg.norm(displacement))
            actual_direction = displacement / displacement_norm
            plus = problem.evaluate_alm_raw(plus_x)
            plus_value = problem._last_value
            minus = problem.evaluate_alm_raw(minus_x)
            minus_value = problem._last_value
            self.assertFalse(plus.rejected)
            self.assertFalse(minus.rejected)
            value_fd = (plus_value - minus_value) / displacement_norm
            value_errors.append(
                relative_error(value_fd, float(gradient @ actual_direction))
            )
            base_fd = (plus.base_value - minus.base_value) / displacement_norm
            base_errors.append(
                relative_error(base_fd, float(raw.base_grad @ actual_direction))
            )
            for index in range(len(row_errors)):
                finite_difference = (
                    plus.values[index] - minus.values[index]
                ) / displacement_norm
                analytic = float(raw.grads[index] @ actual_direction)
                row_errors[index].append(relative_error(finite_difference, analytic))
        return raw, value_errors, base_errors, row_errors

    def _assert_taylor_errors(self, label, errors):
        self.assertTrue(np.all(np.isfinite(errors)), label)
        self.assertLess(errors[-1], 1.0e-5, label)
        if errors[0] > 1.0e-5:
            self.assertLess(errors[-1], 0.1 * errors[0], label)

    @staticmethod
    def _zero_weights(**overrides):
        values = {
            "res_weight": 0.0,
            "iotas_weight": 0.0,
            "single_stage_qs_weight": 0.0,
            "length_weight": 0.0,
            "cc_weight": 0.0,
            "curvature_weight": 0.0,
            "single_stage_poloidal_weight": 0.0,
            "single_stage_width_weight": 0.0,
            "single_stage_selfint_weight": 0.0,
            "single_stage_self_envelope_weight": 0.0,
            "hardware_keepout_weight": 0.0,
            "vessel_keepout_weight": 0.0,
        }
        values.update(overrides)
        return values

    def test_cs_term_taylor_on_live_surface(self):
        problem, _settings_value = self._problem(
            cs_dist=1.5, cs_weight=1.0, **self._zero_weights()
        )
        term = problem._terms["cs"].objective
        distance = term.distance
        distance.recompute_bell()
        distance.compute_candidates()
        banana_index = self.packet.coil_groups.banana[0]
        self.assertIn(banana_index, [index for index, _ in distance.candidates])
        x0 = problem.x.copy()
        value, gradient = problem.value_and_grad(x0)
        self.assertGreater(distance.J(), 0.0)
        self.assertTrue(np.all(np.isfinite(gradient)))
        direct = np.asarray(
            distance.dJ(partials=True)(problem.biot_savart), dtype=float
        )
        total = np.asarray(term.dJ(partials=True)(problem.biot_savart), dtype=float)
        response = total - direct
        self.assertGreater(float(np.linalg.norm(direct)), 0.0)
        self.assertGreater(float(np.linalg.norm(response)), 0.0)
        direction = np.random.default_rng(43).normal(size=x0.size)
        direction /= np.linalg.norm(direction)
        errors = []
        for step in (2.0e-4, 1.0e-4, 5.0e-5):
            plus_x = x0 + step * direction
            minus_x = x0 - step * direction
            delta = float((plus_x - minus_x) @ direction)
            plus, _ = problem.value_and_grad(plus_x)
            minus, _ = problem.value_and_grad(minus_x)
            problem.value_and_grad(x0)
            finite_difference = (plus - minus) / delta
            analytic = float(gradient @ direction)
            errors.append(abs(finite_difference - analytic) / abs(finite_difference))
        self.assertGreater(errors[0], errors[-1])
        self.assertLess(errors[-1], 1.0e-5)

    def test_coil_surface_row_taylor_on_live_surface(self):
        problem, _settings_value = self._problem()
        x0 = problem.x.copy()
        raw = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw.rejected)
        index = problem.alm_row_names().index("coil_surface_spacing")
        direction = np.random.default_rng(47).normal(size=x0.size)
        direction /= np.linalg.norm(direction)
        errors = []
        for step in (2.0e-4, 1.0e-4, 5.0e-5):
            plus_x = x0 + step * direction
            minus_x = x0 - step * direction
            delta = float((plus_x - minus_x) @ direction)
            plus = problem.evaluate_alm_raw(plus_x)
            minus = problem.evaluate_alm_raw(minus_x)
            self.assertFalse(plus.rejected)
            self.assertFalse(minus.rejected)
            finite_difference = (plus.values[index] - minus.values[index]) / delta
            analytic = float(raw.grads[index] @ direction)
            errors.append(abs(finite_difference - analytic) / max(1.0, abs(analytic)))
        problem.evaluate_alm_raw(x0)
        self.assertGreater(errors[0], errors[-1])
        self.assertLess(errors[-1], 1.0e-6)

    def test_coil_surface_hard_value_tracks_live_surface(self):
        problem, _settings_value = self._problem()
        stale_surface = load(str(self.packet.surface_path)).surface
        stale_points = np.asarray(stale_surface.gamma(), dtype=float).reshape((-1, 3))
        stale_points = stale_points.copy()
        x0 = problem.x.copy()
        names = list(problem.dof_names)
        index = next(i for i, name in enumerate(names) if name.endswith(":phic(0)"))
        direction = np.zeros(x0.size)
        direction[index] = 1.0
        raw = problem.evaluate_alm_raw(x0 + 1.0e-2 * direction)
        self.assertFalse(raw.rejected)
        row = problem.alm_row_names().index("coil_surface_spacing")
        threshold = float(raw.thresholds["coil_surface_spacing"])
        live_points = np.asarray(
            problem.boozer_surface.surface.gamma(), dtype=float
        ).reshape((-1, 3))
        coil_points = [
            np.asarray(coil.curve.gamma(), dtype=float) for coil in problem.coils
        ]

        def minimum(surface_points):
            return min(
                float(
                    np.min(
                        np.linalg.norm(
                            surface_points[None, :, :]
                            - curve_points[:, None, :],
                            axis=2,
                        )
                    )
                )
                for curve_points in coil_points
            )

        live_hard = threshold - minimum(live_points)
        stale_hard = threshold - minimum(stale_points)
        self.assertLessEqual(
            abs(raw.hard_values[row] - live_hard), 1.0e-12 * abs(live_hard)
        )
        self.assertGreater(
            abs(live_hard - stale_hard), 1.0e-8 * max(1.0, abs(live_hard))
        )

    def test_distance_candidates_are_sorted_and_repeatable(self):
        problem, _settings_value = self._problem()
        cc = problem._terms["cc"].objective
        cs = problem._terms["cs"].objective.distance
        for name, term in (("cc", cc), ("cs", cs)):
            with self.subTest(term=name):
                term.recompute_bell()
                term.compute_candidates()
                self.assertEqual(term.candidates, sorted(term.candidates))
                self.assertGreater(len(term.candidates), 1)
                values = []
                for _ in range(20):
                    term.recompute_bell()
                    values.append(term.J())
                self.assertTrue(all(value == values[0] for value in values))

    def test_two_fresh_builds_are_bit_identical(self):
        first, _settings_value = self._problem()
        second, _settings_value = self._problem()
        x = first.x.copy()
        first_value, first_gradient = first.value_and_grad(x)
        second_value, second_gradient = second.value_and_grad(x)
        self.assertEqual(first_value, second_value)
        self.assertTrue(np.array_equal(first_gradient, second_gradient))
        first_raw = first.evaluate_alm_raw(x)
        second_raw = second.evaluate_alm_raw(x)
        self.assertFalse(first_raw.rejected)
        self.assertFalse(second_raw.rejected)
        self.assertEqual(first_raw.base_value, second_raw.base_value)
        for attribute in (
            "base_grad",
            "values",
            "grads",
            "hard_values",
            "dual_update_values",
        ):
            self.assertTrue(
                np.array_equal(
                    getattr(first_raw, attribute), getattr(second_raw, attribute)
                ),
                attribute,
            )
        self.assertEqual(first_raw.row_names, second_raw.row_names)
        self.assertEqual(first_raw.thresholds, second_raw.thresholds)
        self.assertEqual(first_raw.diagnostics, second_raw.diagnostics)

    def test_snapshot_restore_is_bit_identical_with_active_distances(self):
        for warmstart in (False, True):
            with self.subTest(chord_newton_warmstart=warmstart):
                problem, _settings_value = self._problem(
                    boozer_chord_newton_warmstart=warmstart
                )
                self.assertGreater(problem._terms["cc"].weight, 0.0)
                self.assertGreater(problem._terms["cs"].weight, 0.0)
                x0 = problem.x.copy()
                value, gradient = problem.value_and_grad(x0)
                self.assertGreater(problem.term_values()["cc"], 0.0)
                self.assertGreater(problem.term_values()["cs"], 0.0)
                snapshot = problem.snapshot()
                problem.value_and_grad(x0 + 1.0e-2 * np.arange(x0.size))
                problem.restore(snapshot)
                value_again, gradient_again = problem.value_and_grad(snapshot.x)
                self.assertEqual(value, value_again)
                self.assertTrue(np.array_equal(gradient, gradient_again))

    def test_alm_base_is_the_donor_composition(self):
        problem, _settings_value = self._problem(
            iota_target=self.packet.iota + 0.05
        )
        x0 = problem.x.copy()
        value, _gradient = problem.value_and_grad(x0)
        raw = problem.evaluate_alm_raw(x0)
        self.assertEqual(
            sso._BASE_TERM_NAMES, ("qs", "res", "iotas", "self_envelope")
        )
        self.assertNotIn("length", sso._BASE_TERM_NAMES)
        base = sum(problem.term_values()[name] for name in sso._BASE_TERM_NAMES)
        self.assertGreater(abs(base), 0.0)
        self.assertLessEqual(abs(raw.base_value - base), 1.0e-12 * abs(base))
        self.assertGreater(abs(value - raw.base_value), 1.0e-3)
        self.assertNotEqual(problem.term_values()["length"], 0.0)
        self.assertNotEqual(problem.term_values()["cc"], 0.0)

    def test_boozer_stage_selection_and_final_taylor(self):
        initial, _initial_settings = self._problem(single_stage_qs_weight=0.0)
        final, _final_settings = self._problem(
            boozer_stage="final", single_stage_qs_weight=0.0
        )
        initial_residual = initial._terms["res"].objective
        final_residual = final._terms["res"].objective
        self.assertNotEqual(
            initial.term_values()["res"], final.term_values()["res"]
        )
        self.assertEqual(initial_residual.grid_multiplier, 1)
        self.assertIsNone(initial_residual.weight_inv_modB)
        self.assertEqual(final_residual.grid_multiplier, 4)
        self.assertTrue(final_residual.weight_inv_modB)
        upstream = BoozerResidual(initial.boozer_surface, initial.biot_savart)
        value_port = initial_residual.J()
        value_upstream = upstream.J()
        self.assertGreater(abs(value_upstream), 0.0)
        self.assertLessEqual(
            abs(value_port - value_upstream),
            1.0e-13 * abs(value_upstream),
        )
        gradient_port = np.asarray(
            initial_residual.dJ(partials=True)(initial.biot_savart), dtype=float
        )
        gradient_upstream = np.asarray(
            upstream.dJ(partials=True)(initial.biot_savart), dtype=float
        )
        self.assertGreater(float(np.linalg.norm(gradient_upstream)), 0.0)
        self.assertLessEqual(
            float(np.linalg.norm(gradient_port - gradient_upstream)),
            1.0e-12 * float(np.linalg.norm(gradient_upstream)),
        )
        x0 = final.x.copy()
        final.value_and_grad(x0)
        direction = np.random.default_rng(31).normal(size=x0.size)
        direction /= np.linalg.norm(direction)
        term = final._terms["res"]
        errors = []
        for step in (2.0e-4, 1.0e-4):
            final.value_and_grad(x0 + step * direction)
            plus = final.term_values()["res"]
            final.value_and_grad(x0 - step * direction)
            minus = final.term_values()["res"]
            final.value_and_grad(x0)
            finite_difference = (plus - minus) / (2.0 * step)
            analytic = term.weight * float(
                term.objective.dJ(partials=True)(final.biot_savart) @ direction
            )
            errors.append(
                abs(finite_difference - analytic) / max(1.0, abs(analytic))
            )
        self.assertGreater(errors[0], errors[-1])
        self.assertLess(errors[-1], 1.0e-3)

    def test_refined_boozer_residual_missing_plu_contract(self):
        problem, _settings = self._problem(single_stage_qs_weight=0.0)
        residual = problem._terms["res"].objective
        booz = problem.boozer_surface
        # Recompute fresh partials before Derivative.__call__ mutates OptimizableDefaultDict.
        residual.recompute_bell()
        ref_val = residual.J()
        ref_partial = residual.dJ(partials=True)
        ref_keys = list(ref_partial.data.keys())
        ref_grad = ref_partial(residual)
        self.assertTrue(math.isfinite(ref_val))

        orig_res = dict(booz.res)
        # Failed solve with PLU=None returns NaN without caching stale finite values.
        booz.res = dict(orig_res, success=False, PLU=None)
        booz.need_to_run_code = False
        residual.recompute_bell()
        self.assertTrue(math.isnan(residual.J()))
        self.assertTrue(math.isnan(residual.J()))
        d_partial = residual.dJ(partials=True)
        self.assertEqual(list(d_partial.data.keys()), ref_keys)
        self.assertEqual(d_partial(problem.biot_savart).shape, problem.biot_savart.x.shape)
        self.assertTrue(np.all(np.isnan(d_partial(problem.biot_savart))))
        self.assertTrue(np.all(np.isnan(residual.dJ())))
        self.assertIsNone(residual._J)
        self.assertIsNone(residual._dJ)

        # Successful solve lacking PLU raises RuntimeError loudly.
        booz.res = {k: v for k, v in orig_res.items() if k != "PLU"}
        booz.res["success"] = True
        residual.recompute_bell()
        with self.assertRaises(RuntimeError):
            residual.J()
        with self.assertRaises(RuntimeError):
            residual.dJ()

        # Recovery restores exact value and gradient.
        booz.res = orig_res
        residual.recompute_bell()
        self.assertEqual(residual.J(), ref_val)
        np.testing.assert_allclose(residual.dJ(), ref_grad, rtol=1e-14, atol=1e-15)

    def test_refined_boozer_residual_distinct_biotsavart_and_exact_mode_missing_plu_parity(self):
        problem, _settings = self._problem(single_stage_qs_weight=0.0)
        booz = problem.boozer_surface
        orig_res = dict(booz.res)
        full_coils = list(problem.biot_savart.coils)
        problem._terms["res"].objective.recompute_bell()
        full_keys = list(problem._terms["res"].objective.dJ(partials=True).data.keys())

        # 1. LS mode with reordered and subset distinct biot_savart matches converged keyset/order.
        distinct_fields = [
            ("reordered", BiotSavart(list(reversed(full_coils)))),
            ("subset", BiotSavart(full_coils[:2])),
        ]
        for label, field in distinct_fields:
            with self.subTest(mode="ls", field=label):
                booz.res = dict(orig_res)
                booz.need_to_run_code = False
                res_obj = sso._RefinedBoozerResidual(booz, field, grid_multiplier=1)
                conv_partial = res_obj.dJ(partials=True)
                conv_keys = list(conv_partial.data.keys())
                if label == "subset":
                    self.assertLess(len(conv_keys), len(full_keys))
                else:
                    self.assertEqual(len(conv_keys), len(full_keys))
                    self.assertNotEqual(conv_keys, full_keys)

                booz.res = dict(orig_res, success=False, PLU=None)
                booz.need_to_run_code = False
                res_obj.recompute_bell()
                self.assertTrue(math.isnan(res_obj.J()))
                fail_partial = res_obj.dJ(partials=True)
                self.assertEqual(list(fail_partial.data.keys()), conv_keys)
                for key, ref_arr in conv_partial.data.items():
                    self.assertEqual(fail_partial.data[key].shape, ref_arr.shape)
                    self.assertTrue(np.all(np.isnan(fail_partial.data[key])))

        # 2. Mixed exact mode (constraint_weight != None solved with exact Newton) with subset field + alias.
        _, _, ma_n, nfp_n, bs_n = get_data("ncsx")
        phis_n = np.linspace(0.0, 1.0 / nfp_n, 5, endpoint=False)
        thetas_n = np.linspace(0.0, 1.0, 5, endpoint=False)
        s_n = SurfaceXYZTensorFourier(
            mpol=2,
            ntor=2,
            stellsym=True,
            nfp=nfp_n,
            quadpoints_phi=phis_n,
            quadpoints_theta=thetas_n,
        )
        s_n.fit_to_curve(ma_n, 0.1, flip_theta=True)
        base_curve0 = (
            bs_n.coils[0].curve.curve
            if hasattr(bs_n.coils[0].curve, "curve")
            else bs_n.coils[0].curve
        )
        alias_curve = CurveXYZFourier(
            base_curve0.quadpoints, base_curve0.order, dofs=base_curve0.dofs
        )
        vol_n = Volume(s_n)
        booz_exact = BoozerSurface(bs_n, s_n, vol_n, vol_n.J(), constraint_weight=1.0)
        G0_n = sum(abs(c.current.get_value()) for c in bs_n.coils) * simsoptpp.MU0
        res_ex = booz_exact.solve_residual_equation_exactly_newton(
            tol=1e-12, maxiter=20, iota=-0.406, G=G0_n
        )
        self.assertTrue(res_ex["success"])
        self.assertEqual(res_ex["type"], "exact")

        sub_bs_n = BiotSavart(list(bs_n.coils[1:2]))
        refined_exact = sso._RefinedBoozerResidual(
            booz_exact, sub_bs_n, grid_multiplier=1, weight_inv_modB=False
        )
        conv_exact = refined_exact.dJ(partials=True)
        conv_exact_keys = list(conv_exact.data.keys())
        self.assertIn(alias_curve, conv_exact_keys)
        sub_curve = (
            sub_bs_n.coils[0].curve.curve
            if hasattr(sub_bs_n.coils[0].curve, "curve")
            else sub_bs_n.coils[0].curve
        )
        self.assertIs(conv_exact_keys[0], sub_curve)

        booz_exact.res = dict(res_ex, success=False, PLU=None)
        booz_exact.need_to_run_code = False
        refined_exact.recompute_bell()
        self.assertTrue(math.isnan(refined_exact.J()))
        fail_exact = refined_exact.dJ(partials=True)
        self.assertEqual(list(fail_exact.data.keys()), conv_exact_keys)
        for key, ref_arr in conv_exact.data.items():
            self.assertEqual(fail_exact.data[key].shape, ref_arr.shape)
            self.assertTrue(np.all(np.isnan(fail_exact.data[key])))

    @staticmethod
    def _trial_x(problem):
        x0 = problem.x.copy()
        names = list(problem.dof_names)
        index = next(i for i, name in enumerate(names) if name.endswith(":phic(0)"))
        direction = np.zeros(x0.size)
        direction[index] = 1.0
        return x0 + 1.0e-2 * direction

    def test_value_and_grad_reject_solved_skips_terms_and_restores_state(self):
        problem = self.centered_problem
        x0 = problem.x.copy()
        value_before, gradient_before = problem.value_and_grad(x0)
        trial = self._trial_x(problem)
        seen = []
        reason = "synthetic_rejected_trial"

        def reject(trial_x):
            seen.append(np.array(trial_x, copy=True))
            return reason

        with mock.patch.object(
            problem._terms["length"],
            "value",
            side_effect=AssertionError("term evaluated"),
        ):
            value, gradient = problem.value_and_grad(trial, reject_solved=reject)
        self.assertEqual(len(seen), 1)
        self.assertTrue(np.array_equal(seen[0], trial))
        self.assertTrue(math.isnan(value))
        self.assertTrue(np.all(np.isnan(gradient)))
        self.assertEqual(gradient.shape, (len(problem.dof_names),))
        evaluation = problem.last_evaluation()
        self.assertIsNotNone(evaluation)
        self.assertEqual(evaluation.rejection_reason, reason)
        self.assertTrue(math.isnan(evaluation.value))
        self.assertTrue(np.all(np.isnan(evaluation.grad)))
        self.assertIsNone(evaluation.hard_row_values)
        self.assertTrue(evaluation.report.success)
        value_after, gradient_after = problem.value_and_grad(x0)
        self.assertEqual(value_before, value_after)
        self.assertTrue(np.array_equal(gradient_before, gradient_after))

    def test_evaluate_alm_raw_reject_solved_skips_rows_and_terms_and_restores_state(self):
        problem = self.centered_problem
        x0 = problem.x.copy()
        raw_before = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw_before.rejected)
        trial = self._trial_x(problem)
        seen = []
        reason = "synthetic_rejected_alm_trial"

        def reject(trial_x):
            seen.append(np.array(trial_x, copy=True))
            return reason

        with mock.patch.object(
            problem._terms["length"],
            "value",
            side_effect=AssertionError("term evaluated"),
        ), mock.patch.object(
            sso.SingleStageProblem,
            "_row_values",
            side_effect=AssertionError("rows evaluated"),
        ):
            raw = problem.evaluate_alm_raw(trial, reject_solved=reject)
        self.assertEqual(len(seen), 1)
        self.assertTrue(np.array_equal(seen[0], trial))
        self.assertTrue(raw.rejected)
        self.assertEqual(raw.diagnostics["rejected_reason"], reason)
        self.assertEqual(raw.row_names, problem.alm_row_names())
        self.assertTrue(math.isnan(raw.base_value))
        self.assertTrue(np.all(np.isnan(raw.base_grad)))
        self.assertTrue(np.all(np.isnan(raw.values)))
        self.assertTrue(np.all(np.isnan(raw.grads)))
        self.assertTrue(np.all(np.isnan(raw.hard_values)))
        self.assertTrue(np.all(np.isnan(raw.dual_update_values)))
        evaluation = problem.last_evaluation()
        self.assertIsNotNone(evaluation)
        self.assertEqual(evaluation.rejection_reason, reason)
        self.assertTrue(math.isnan(evaluation.value))
        self.assertTrue(np.all(np.isnan(evaluation.grad)))
        self.assertIsNone(evaluation.hard_row_values)
        self.assertTrue(evaluation.report.success)
        raw_after = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw_after.rejected)
        self.assertEqual(raw_after.base_value, raw_before.base_value)
        self.assertTrue(np.array_equal(raw_after.base_grad, raw_before.base_grad))
        self.assertTrue(np.array_equal(raw_after.values, raw_before.values))
        self.assertTrue(np.array_equal(raw_after.hard_values, raw_before.hard_values))
        with self.assertRaises(ValueError):
            problem.evaluate_alm_raw(x0, reject_solved="not callable")

    def test_value_and_grad_keep_callbacks_match_plain_call(self):
        problem = self.centered_problem
        x0 = problem.x.copy()
        plain_value, plain_gradient = problem.value_and_grad(x0)
        explicit_value, explicit_gradient = problem.value_and_grad(
            x0, reject_solved=None
        )
        seen = []

        def keep(trial_x):
            seen.append(np.array(trial_x, copy=True))
            return None

        kept_value, kept_gradient = problem.value_and_grad(x0, reject_solved=keep)
        self.assertEqual(len(seen), 1)
        self.assertTrue(np.array_equal(seen[0], x0))
        self.assertEqual(explicit_value, plain_value)
        self.assertTrue(np.array_equal(explicit_gradient, plain_gradient))
        self.assertEqual(kept_value, plain_value)
        self.assertTrue(np.array_equal(kept_gradient, plain_gradient))

    def test_value_and_grad_with_hard_rows_matches_alm_raw(self):
        problem = self.centered_problem
        x0 = problem.x.copy()
        plain_value, plain_gradient = problem.value_and_grad(x0)
        hard_value, hard_gradient = problem.value_and_grad(x0, with_hard_rows=True)
        self.assertEqual(hard_value, plain_value)
        self.assertTrue(np.array_equal(hard_gradient, plain_gradient))
        evaluation = problem.last_evaluation()
        self.assertIsNotNone(evaluation)
        self.assertIsNotNone(evaluation.hard_row_values)
        self.assertEqual(set(evaluation.hard_row_values), set(problem.alm_row_names()))
        self.assertFalse(evaluation.grad.flags.writeable)
        with self.assertRaises(TypeError):
            evaluation.hard_row_values["coil_coil_spacing"] = 0.0
        raw = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw.rejected)
        expected = {
            name: float(value)
            for name, value in zip(raw.row_names, raw.hard_values)
        }
        self.assertEqual(dict(evaluation.hard_row_values), expected)
        raw_evaluation = problem.last_evaluation()
        self.assertIsNotNone(raw_evaluation)
        self.assertEqual(dict(raw_evaluation.hard_row_values), expected)

    def test_last_evaluation_after_success_failed_solve_and_rejection(self):
        problem, _settings_value = self._problem()
        self.assertIsNone(problem.last_evaluation())
        x0 = problem.x.copy()
        value, gradient = problem.value_and_grad(x0)
        success = problem.last_evaluation()
        self.assertIsNotNone(success)
        self.assertEqual(success.value, value)
        self.assertTrue(np.array_equal(success.grad, gradient))
        self.assertFalse(success.grad.flags.writeable)
        self.assertEqual(dict(success.term_values), dict(problem.term_values()))
        self.assertEqual(success.report, problem.last_surface_solve)
        self.assertIsNot(success.report, problem.last_surface_solve)
        self.assertIsNone(success.rejection_reason)
        self.assertIsNone(success.hard_row_values)
        with self.assertRaises(TypeError):
            success.term_values["res"] = 0.0
        raw = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw.rejected)
        raw_evaluation = problem.last_evaluation()
        self.assertIsNotNone(raw_evaluation)
        self.assertEqual(raw_evaluation.value, value)
        self.assertTrue(np.array_equal(raw_evaluation.grad, gradient))
        self.assertEqual(dict(raw_evaluation.thresholds), raw.thresholds)
        self.assertIsNotNone(raw_evaluation.hard_row_values)
        trial = self._trial_x(problem)
        with mock.patch.object(
            problem.boozer_surface, "run_code", return_value={"success": False}
        ):
            failed_value, failed_gradient = problem.value_and_grad(trial)
        self.assertTrue(math.isnan(failed_value))
        self.assertTrue(np.all(np.isnan(failed_gradient)))
        failed = problem.last_evaluation()
        self.assertIsNotNone(failed)
        self.assertTrue(math.isnan(failed.value))
        self.assertTrue(np.all(np.isnan(failed.grad)))
        self.assertFalse(failed.report.success)
        self.assertIsNone(failed.rejection_reason)
        self.assertIsNone(failed.hard_row_values)
        self.assertTrue(all(entry == 0.0 for entry in failed.term_values.values()))
        reason = "synthetic_rejection_reason"
        rejected_value, rejected_gradient = problem.value_and_grad(
            trial, reject_solved=lambda trial_x: reason
        )
        self.assertTrue(math.isnan(rejected_value))
        self.assertTrue(np.all(np.isnan(rejected_gradient)))
        rejected = problem.last_evaluation()
        self.assertIsNotNone(rejected)
        self.assertTrue(math.isnan(rejected.value))
        self.assertTrue(np.all(np.isnan(rejected.grad)))
        self.assertTrue(rejected.report.success)
        self.assertEqual(rejected.rejection_reason, reason)
        self.assertIsNone(rejected.hard_row_values)

    def test_value_and_grad_taylor(self):
        centered = self.centered_problem
        _raw, value_errors, base_errors, _row_errors = self._taylor_every_row(
            centered
        )
        self.assertEqual(self._centered_settings.weights["res"], 1000.0)
        self.assertEqual(self._centered_settings.weights["iotas"], 100.0)
        self.assertEqual(self._centered_settings.weights["qs"], 1.0)
        self._assert_taylor_errors("value_and_grad", value_errors)
        self._assert_taylor_errors("base", base_errors)

    def test_centered_rows_taylor(self):
        centered = self.centered_problem
        x0 = centered.x.copy()
        _raw, _value_errors, _base_errors, row_errors = self._taylor_every_row(
            centered
        )
        self.assertIn("lcfs_major_radius", centered.alm_row_names())
        self.assertIn("lcfs_minor_radius", centered.alm_row_names())
        for name, errors in zip(centered.alm_row_names(), row_errors):
            with self.subTest(row=name):
                self._assert_taylor_errors(name, errors)
        raw = centered.evaluate_alm_raw(x0)
        rows = centered.alm_row_names()
        self.assertAlmostEqual(
            raw.values[rows.index("lcfs_major_radius")],
            centered.boozer_surface.surface.major_radius()
            - raw.thresholds["lcfs_major_radius"],
            places=12,
        )
        self.assertAlmostEqual(
            raw.values[rows.index("lcfs_minor_radius")],
            centered.boozer_surface.surface.minor_radius()
            - raw.thresholds["lcfs_minor_radius"],
            places=12,
        )

    def test_edge_envelope_rows_taylor(self):
        edge_settings = dataclasses.replace(
            self._centered_settings,
            lcfs_constraint_mode="edge_envelope",
            winding_surface_free=sso.WindingSurfaceFreedom(
                mpol=0, ntor=0, r0=True, minor=True
            ),
        )
        edge = sso.build_single_stage_problem(self.packet, WOUT, edge_settings)
        _raw, _value_errors, _base_errors, edge_row_errors = self._taylor_every_row(
            edge
        )
        self.assertIn("lcfs_outboard_edge", edge.alm_row_names())
        self.assertIn("lcfs_inboard_edge", edge.alm_row_names())
        self.assertGreater(
            len(edge.dof_names), len(self.centered_problem.dof_names)
        )
        for name, errors in zip(edge.alm_row_names(), edge_row_errors):
            if not name.startswith("lcfs_"):
                continue
            with self.subTest(edge_row=name):
                self._assert_taylor_errors(name, errors)

    def test_surface_response_is_reproducible(self):
        problem = self.centered_problem
        x0 = problem.x.copy()
        problem.value_and_grad(x0)
        surface = problem.boozer_surface.surface
        surface_base = np.asarray(surface.get_dofs(), dtype=float).copy()
        names = list(problem.dof_names)
        index = next(i for i, name in enumerate(names) if name.endswith(":phic(0)"))
        direction = np.zeros(x0.size)
        direction[index] = 1.0
        problem.value_and_grad(x0 + 1.0e-2 * direction)
        problem.value_and_grad(x0)
        self.assertLess(
            float(np.linalg.norm(surface.get_dofs() - surface_base)), 1.0e-8
        )

    def test_lcfs_finite_differences_stable(self):
        problem = self.centered_problem
        x0 = problem.x.copy()
        surface = problem.boozer_surface.surface
        names = list(problem.dof_names)
        index = next(i for i, name in enumerate(names) if name.endswith(":phic(0)"))
        direction = np.zeros(x0.size)
        direction[index] = 1.0
        major_differences = []
        minor_differences = []
        for step in (2.0e-2, 1.0e-2, 5.0e-3):
            problem.value_and_grad(x0 + step * direction)
            major_plus = float(surface.major_radius())
            minor_plus = float(surface.minor_radius())
            problem.value_and_grad(x0 - step * direction)
            major_minus = float(surface.major_radius())
            minor_minus = float(surface.minor_radius())
            problem.value_and_grad(x0)
            major_differences.append((major_plus - major_minus) / (2.0 * step))
            minor_differences.append((minor_plus - minor_minus) / (2.0 * step))
        for differences in (major_differences, minor_differences):
            spread = abs(differences[0] - differences[-1]) / max(
                1.0, abs(differences[-1])
            )
            self.assertLess(spread, 5.0e-2)

    def test_centered_lcfs_threshold_gradient(self):
        problem, _settings_value = self._problem(
            winding_surface_free_r0=True,
            winding_surface_free_minor=True,
            single_stage_qs_weight=0.0,
        )
        x0 = problem.x.copy()
        raw = problem.evaluate_alm_raw(x0)
        names = list(problem.dof_names)
        rows = problem.alm_row_names()
        for target, row in (
            ("rc(0,0)", "lcfs_major_radius"),
            ("rc(1,0)", "lcfs_minor_radius"),
        ):
            index = next(i for i, name in enumerate(names) if name.endswith(f":{target}"))
            direction = np.zeros(x0.size)
            direction[index] = 1.0
            row_index = rows.index(row)
            errors = []
            for step in (1.0e-4, 5.0e-5, 2.5e-5):
                plus_x = x0 + step * direction
                minus_x = x0 - step * direction
                delta = float((plus_x - minus_x) @ direction)
                plus = problem.evaluate_alm_raw(plus_x)
                minus = problem.evaluate_alm_raw(minus_x)
                finite_difference = (
                    plus.values[row_index] - minus.values[row_index]
                ) / delta
                analytic = float(raw.grads[row_index] @ direction)
                errors.append(
                    abs(finite_difference - analytic) / abs(finite_difference)
                )
            with self.subTest(row=row):
                if errors[0] > 1.0e-5:
                    self.assertGreater(errors[0], errors[-1])
                self.assertLess(errors[-1], 1.0e-5)
        perturbed = x0.copy()
        perturbed[next(i for i, name in enumerate(names) if name.endswith(":rc(0,0)"))] += 0.01
        raw_perturbed = problem.evaluate_alm_raw(perturbed)
        surface = problem._banana_curves[0].surf
        self.assertAlmostEqual(
            raw_perturbed.thresholds["lcfs_major_radius"],
            float(surface.get_rc(0, 0)),
            places=12,
        )

    def test_winding_freedom_beyond_loaded_modes_raises(self):
        with self.assertRaises(ValueError):
            self._problem(winding_surface_free_mpol=2)
        with self.assertRaises(ValueError):
            self._problem(winding_surface_free_ntor=1)

    @unittest.skipUnless(
        alm_adapter.alm_core_available(),
        "requires optional simsopt-alm package",
    )
    def test_free_winding_augmented_lcfs_gradient_matches_fd(self):
        """Major 1: full ALM augmented gradient with free winding radii matches FD."""
        edge_settings = dataclasses.replace(
            self._centered_settings,
            lcfs_constraint_mode="edge_envelope",
            winding_surface_free=sso.WindingSurfaceFreedom(
                mpol=0, ntor=0, r0=True, minor=True
            ),
        )
        problem = sso.build_single_stage_problem(self.packet, WOUT, edge_settings)
        x0 = problem.x.copy()
        raw0 = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw0.rejected)
        self.assertIn("lcfs_inboard_edge", raw0.threshold_grads)
        lam = np.full(len(raw0.row_names), 0.25, dtype=float)
        mu = 2.0
        terms0 = alm_adapter.augmented_terms(raw0, "single_stage", lam, mu)
        r0_idx = next(i for i, name in enumerate(problem.dof_names) if name.endswith(":rc(0,0)"))
        a_idx = next(i for i, name in enumerate(problem.dof_names) if name.endswith(":rc(1,0)"))
        for idx in (r0_idx, a_idx):
            errors = []
            for h in (1.0e-5, 5.0e-6, 2.5e-6):
                xp, xm = x0.copy(), x0.copy()
                xp[idx] += h
                xm[idx] -= h
                tp = alm_adapter.augmented_terms(
                    problem.evaluate_alm_raw(xp), "single_stage", lam, mu
                ).total
                tm = alm_adapter.augmented_terms(
                    problem.evaluate_alm_raw(xm), "single_stage", lam, mu
                ).total
                fd = (tp - tm) / (2.0 * h)
                errors.append(abs(float(terms0.grad[idx]) - fd))
            self.assertLess(errors[-1], 1.0e-5)

    def test_moving_poloidal_frame_gradient_matches_fd(self):
        """Major 2: freeing rc(0,0) includes explicit poloidal-frame derivative."""
        surf = SurfaceRZFourier(nfp=1, stellsym=True, mpol=1, ntor=0)
        surf.set_rc(0, 0, 3.0)
        surf.set_rc(1, 0, 0.5)
        surf.set_zs(1, 0, 0.5)
        surf.fix_all()
        curve = CurveCWSFourierCPP(64, 3, surf, G=0, H=0)
        curve.x = np.concatenate(
            (
                np.zeros(4),
                np.array([0.2, 0.0, 0.0]),
                np.array([0.5, 0.2, 0.0, 0.0]),
                np.zeros(3),
            )
        )
        curve.fix_all()
        surf.unfix("rc(0,0)")

        # Pure radial shift of circular winding torus leaves inboard poloidal angles invariant -> d/d(rc(0,0)) == 0.
        pol = coil_terms.PoloidalExtent(curve, 3.0, 0.25)
        grad_pol = float(pol.dJ(partials=True)(surf)[0])
        h = 1.0e-6
        surf.set_rc(0, 0, 3.0 + h)
        jp = pol.J()
        surf.set_rc(0, 0, 3.0 - h)
        jm = pol.J()
        surf.set_rc(0, 0, 3.0)
        self.assertAlmostEqual(grad_pol, (jp - jm) / (2.0 * h), places=6)

        _sv, grad_smooth, _hv = coil_terms.smooth_max_poloidal_extent_signed_constraint(
            curve, 3.0, 0.25, 0.05, surf, live_winding_frame=True
        )
        surf.set_rc(0, 0, 3.0 + h)
        sp, _, _ = coil_terms.smooth_max_poloidal_extent_signed_constraint(
            curve, 3.0, 0.25, 0.05, surf, live_winding_frame=True
        )
        surf.set_rc(0, 0, 3.0 - h)
        sm, _, _ = coil_terms.smooth_max_poloidal_extent_signed_constraint(
            curve, 3.0, 0.25, 0.05, surf, live_winding_frame=True
        )
        surf.set_rc(0, 0, 3.0)
        self.assertAlmostEqual(float(grad_smooth[0]), (sp - sm) / (2.0 * h), places=6)
        self.assertAlmostEqual(float(grad_smooth[0]), 0.0, places=6)

        # RotatedCurve wrapper must preserve the moving poloidal frame derivative (M2).
        rot = RotatedCurve(curve, math.pi / 2.0, flip=False)
        _sv_r, grad_rot, _hv_r = coil_terms.smooth_max_poloidal_extent_signed_constraint(
            rot, 3.0, 0.25, 0.05, surf, live_winding_frame=True
        )
        self.assertAlmostEqual(float(grad_rot[0]), 0.0, places=6)

        # ProjectedEllipseWidth must also include the moving-frame derivative (adjacent M2).
        pew = coil_terms.ProjectedEllipseWidth(curve, 3.0, 0.5)
        grad_pew = float(pew.dJ(partials=True)(surf)[0])
        surf.set_rc(0, 0, 3.0 + h)
        pp = pew.J()
        surf.set_rc(0, 0, 3.0 - h)
        pm = pew.J()
        surf.set_rc(0, 0, 3.0)
        self.assertAlmostEqual(grad_pew, (pp - pm) / (2.0 * h), places=6)

    def test_hard_poloidal_and_self_intersect_independent_of_smooth_argmax(self):
        """Major 3: hard/dual reductions take max(hard) independently of smooth argmax."""
        problem, _settings_value = self._problem()
        x0 = problem.x.copy()
        fake_poloidal = [
            (0.17844, np.zeros(len(problem.dof_names)), -0.02),
            (0.11509, np.zeros(len(problem.dof_names)), +0.01),
        ]
        fake_self = [
            (0.08, np.zeros(len(problem.dof_names)), -0.005),
            (0.04, np.zeros(len(problem.dof_names)), +0.003),
        ]
        pol_iter = iter(fake_poloidal * 2)
        self_iter = iter(fake_self * 2)
        orig_curves = problem._banana_curves
        problem._banana_curves = [orig_curves[0], orig_curves[0]]
        try:
            with (
                mock.patch.object(
                    coil_terms,
                    "smooth_max_poloidal_extent_signed_constraint",
                    side_effect=lambda *_a, **_kw: next(pol_iter),
                ),
                mock.patch.object(
                    sso,
                    "_self_intersect_signed_row",
                    side_effect=lambda *_a, **_kw: next(self_iter),
                ),
            ):
                raw = problem.evaluate_alm_raw(x0)
        finally:
            problem._banana_curves = orig_curves
        idx_p = raw.row_names.index("poloidal_extent")
        idx_s = raw.row_names.index("self_intersect")
        self.assertAlmostEqual(float(raw.values[idx_p]), 0.17844)
        self.assertAlmostEqual(float(raw.hard_values[idx_p]), 0.01)
        self.assertAlmostEqual(float(raw.dual_update_values[idx_p]), 0.01)
        self.assertAlmostEqual(float(raw.values[idx_s]), 0.08)
        self.assertAlmostEqual(float(raw.hard_values[idx_s]), 0.003)
        self.assertAlmostEqual(float(raw.dual_update_values[idx_s]), 0.003)

    def test_rejected_public_evaluations_restore_coils_and_surface(self):
        """Major 4: rejected public value_and_grad and evaluate_alm_raw restore full state."""
        problem, _settings_value = self._problem()
        x0 = problem.x.copy()
        problem.value_and_grad(x0)
        surf_before = problem.boozer_surface.surface.get_dofs().copy()
        displaced = x0 + 0.01
        val, _grad = problem.value_and_grad(
            displaced, reject_solved=lambda _x: "forced_reject"
        )
        self.assertTrue(math.isnan(val))
        self.assertTrue(np.array_equal(problem.x, x0))
        self.assertTrue(
            np.array_equal(problem.boozer_surface.surface.get_dofs(), surf_before)
        )
        raw = problem.evaluate_alm_raw(
            displaced, reject_solved=lambda _x: "forced_reject"
        )
        self.assertTrue(raw.rejected)
        self.assertTrue(np.array_equal(problem.x, x0))
        self.assertTrue(
            np.array_equal(problem.boozer_surface.surface.get_dofs(), surf_before)
        )
        # Non-finite evaluation after solve must also restore both coils and surface (M4).
        orig_rows = problem._row_values

        def nan_rows(report, thresholds):
            vals, grads, hard, dual = orig_rows(report, thresholds)
            vals = vals.copy()
            vals[0] = float("nan")
            return vals, grads, hard, dual

        with mock.patch.object(problem, "_row_values", side_effect=nan_rows):
            raw_nan = problem.evaluate_alm_raw(displaced)
        self.assertTrue(raw_nan.rejected)
        self.assertEqual(raw_nan.diagnostics["rejected_reason"], "nonfinite_evaluation")
        self.assertTrue(np.array_equal(problem.x, x0))
        self.assertTrue(
            np.array_equal(problem.boozer_surface.surface.get_dofs(), surf_before)
        )
        # Non-finite hard row in penalty value_and_grad(with_hard_rows=True) must restore state.
        orig_hard = problem._hard_row_values

        def nan_hard(thresholds):
            arr = orig_hard(thresholds).copy()
            arr[0] = float("nan")
            return arr

        with mock.patch.object(problem, "_hard_row_values", side_effect=nan_hard):
            val_h, grad_h = problem.value_and_grad(displaced, with_hard_rows=True)
        self.assertTrue(math.isnan(val_h))
        self.assertTrue(np.all(np.isnan(grad_h)))
        self.assertTrue(np.array_equal(problem.x, x0))
        self.assertTrue(
            np.array_equal(problem.boozer_surface.surface.get_dofs(), surf_before)
        )
        # Non-finite threshold_grads must reject and restore state cleanly.
        with mock.patch.object(
            problem,
            "_threshold_grads",
            return_value={
                "lcfs_major_radius": np.full(len(problem.dof_names), float("nan"))
            },
        ):
            raw_tgrad = problem.evaluate_alm_raw(displaced)
        self.assertTrue(raw_tgrad.rejected)
        self.assertEqual(raw_tgrad.diagnostics["rejected_reason"], "nonfinite_evaluation")
        self.assertTrue(np.array_equal(problem.x, x0))
        self.assertTrue(
            np.array_equal(problem.boozer_surface.surface.get_dofs(), surf_before)
        )

    def test_requested_resolution_controls_applied_to_surface(self):
        """Major 7: settings (nphi, ntheta, mpol, ntor) construct the requested grid/modes
        while preserving half-period midpoint quadrature."""
        resized_settings = dataclasses.replace(
            self._centered_settings, nphi=16, ntheta=17, mpol=4, ntor=5
        )
        problem = sso.build_single_stage_problem(self.packet, WOUT, resized_settings)
        surf = problem.boozer_surface.surface
        self.assertEqual(len(surf.quadpoints_phi), 16)
        self.assertEqual(len(surf.quadpoints_theta), 17)
        self.assertEqual(int(surf.mpol), 4)
        self.assertEqual(int(surf.ntor), 5)
        # Midpoint-preserving resampling: 8 -> 16 on half-period stellsym keeps cos mean == 0.
        nfp = 3
        span = 1.0 / (2.0 * nfp)
        old_mid = (np.arange(8, dtype=float) + 0.5) * (span / 8.0)
        new_mid = sso._resampled_quadpoints(old_mid, 16, span)
        self.assertAlmostEqual(
            float(np.mean(np.cos(2.0 * math.pi * nfp * new_mid))), 0.0, places=14
        )


class BananaFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.packet, cls.volume = _real_packet(
            Path(cls._directory.name), banana_symmetry=True
        )

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_symmetry_family_skip_build_and_evaluation(self):
        field = load(str(self.packet.bs_path))
        start, count = self.packet.coil_groups.banana
        banana_coils = field.coils[start : start + count]
        curves = [coil.curve for coil in banana_coils]
        rotated = [curve for curve in curves if isinstance(curve, RotatedCurve)]
        self.assertGreaterEqual(count, 2)
        self.assertEqual(len(rotated), count - 1)
        lengths = [float(CurveLength(curve).J()) for curve in curves]
        self.assertTrue(
            any(
                lengths[i] == lengths[j]
                for i in range(len(lengths))
                for j in range(i)
            )
        )
        for curve in curves:
            with self.subTest(curve=type(curve).__name__):
                self.assertEqual(coil_terms.self_intersect_neighbor_skip(curve), 4)
        settings = sso.single_stage_settings_from_args(
            _real_args(self.volume),
            self.packet,
            None,
            device=_real_spec(),
        )
        problem = sso.build_single_stage_problem(self.packet, WOUT, settings)
        x0 = problem.x.copy()
        value, gradient = problem.value_and_grad(x0)
        self.assertTrue(math.isfinite(value))
        self.assertTrue(np.all(np.isfinite(gradient)))
        raw = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw.rejected)
        self.assertTrue(np.all(np.isfinite(raw.values)))
        self.assertTrue(np.all(np.isfinite(raw.grads)))
        self.assertEqual(raw.row_names, problem.alm_row_names())
        for name in ("coil_length_upper_bound", "coil_length_min"):
            with self.subTest(row=name):
                self.assertIn(name, raw.row_names)
                index = raw.row_names.index(name)
                self.assertTrue(math.isfinite(raw.values[index]))


class KeepoutWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        directory = Path(cls._directory.name)
        field, boozer, result = _base_objects()
        cls.packet = handoff.write_resume_packet(
            directory,
            biot_savart=field,
            boozer_surface=boozer,
            iota=float(result["iota"]),
            G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
            fields=_fields(),
            stem="seed",
            device=_spec(),
        )

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def _point_cloud_config(self, directory):
        corner = math.hypot(0.2, 0.1)
        clearance = 0.05
        export = schema.write_synthetic_point_cloud_export(
            directory,
            groups={"mount": np.array([[0.0, 3.2, 0.0]])},
            recorded_min_distance_m=corner + clearance,
        )
        args = _args(
            hardware_keepout_backend="point_cloud",
            hardware_keepout_json=export,
            hardware_keepout_required_clearance_mm=clearance * 1000.0,
        )
        return args, export

    def _sdf_config(self, directory):
        manifest = schema.write_synthetic_sdf_export(
            directory,
            groups={
                "mount": schema.SyntheticSdfShape(
                    kind="sphere", center_m=(0.0, 3.2, 0.0), size_m=(0.1, 0.1, 0.1)
                )
            },
            safety_margin_m=0.05,
            error_budget_m=0.01,
        )
        args = _args(
            hardware_keepout_backend="sdf",
            hardware_keepout_sdf_manifest=manifest,
        )
        return args, manifest

    def _check_only(self, args, export_path):
        spec = _spec()
        config = keepout.keepout_config_from_args(args, stage="single_stage", device=spec)
        loaded = keepout.load_keepout(config, device=spec)
        self.assertIsNotNone(loaded)
        settings = sso.single_stage_settings_from_args(args, self.packet, loaded, device=spec)
        problem = sso.build_single_stage_problem(self.packet, WOUT, settings)
        self.assertIn("hardware_keepout", problem.alm_row_names())
        term = problem.hardware_keepout_objective()
        self.assertIsNotNone(term)
        _signed, _gradient, hard, _dual = term.alm_row()
        raw = problem.evaluate_alm_raw(problem.x)
        index = problem.alm_row_names().index("hardware_keepout")
        self.assertEqual(raw.hard_values[index], hard)
        self.assertEqual(
            settings.vessel_keepout_clearance_m,
            spec.hardware_keepout_safety_margin_m,
        )
        self.assertTrue(Path(export_path).is_file())

    def test_point_cloud_wiring(self):
        with tempfile.TemporaryDirectory() as name:
            args, export = self._point_cloud_config(Path(name))
            self._check_only(args, export)

    def test_sdf_wiring(self):
        with tempfile.TemporaryDirectory() as name:
            args, manifest = self._sdf_config(Path(name))
            self._check_only(args, manifest)

    def test_hardware_keepout_objective_accessor(self):
        settings = sso.single_stage_settings_from_args(
            _args(), self.packet, None, device=_spec()
        )
        problem = sso.build_single_stage_problem(self.packet, WOUT, settings)
        self.assertIsNone(problem.hardware_keepout_objective())

    def test_values_only_hard_rows_match_gradient_path_without_row_gradients(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            packet, volume = _real_packet(directory, banana_symmetry=True)
            args, _export = self._point_cloud_config(directory)
            args = argparse.Namespace(
                **{
                    **vars(args),
                    "nphi": 12,
                    "ntheta": 12,
                    "mpol": 3,
                    "ntor": 3,
                    "vol_target": volume,
                }
            )
            spec = _real_spec()
            config = keepout.keepout_config_from_args(
                args, stage="single_stage", device=spec
            )
            loaded = keepout.load_keepout(config, device=spec)
            self.assertIsNotNone(loaded)
            settings = sso.single_stage_settings_from_args(
                args, packet, loaded, device=spec
            )
            problem = sso.build_single_stage_problem(packet, WOUT, settings)
            self.assertGreaterEqual(len(problem._banana_curves), 2)
            self.assertIn("hardware_keepout", problem.alm_row_names())
            x0 = problem.x.copy()
            raw = problem.evaluate_alm_raw(x0)
            self.assertFalse(raw.rejected)
            expected = {
                row_name: float(hard_value)
                for row_name, hard_value in zip(raw.row_names, raw.hard_values)
            }
            keepout_term = problem.hardware_keepout_objective()
            self.assertIsNotNone(keepout_term)
            with mock.patch.object(
                sso,
                "smooth_min_curve_curve_signed_constraint",
                side_effect=AssertionError("coil-coil row gradient evaluated"),
            ), mock.patch.object(
                sso,
                "_curve_surface_signed_row",
                side_effect=AssertionError("coil-surface row gradient evaluated"),
            ), mock.patch.object(
                keepout_term,
                "alm_row",
                side_effect=AssertionError("keep-out row gradient evaluated"),
            ):
                value, gradient = problem.value_and_grad(x0, with_hard_rows=True)
            evaluation = problem.last_evaluation()
            self.assertIsNotNone(evaluation)
            self.assertIsNotNone(evaluation.hard_row_values)
            self.assertEqual(evaluation.value, value)
            self.assertTrue(np.array_equal(evaluation.grad, gradient))
            actual = dict(evaluation.hard_row_values)
            self.assertEqual(set(actual), set(expected))
            for row_name in expected:
                with self.subTest(row=row_name):
                    self.assertEqual(
                        np.float64(actual[row_name]).tobytes(),
                        np.float64(expected[row_name]).tobytes(),
                    )
            plain_value, plain_gradient = problem.value_and_grad(x0)
            self.assertEqual(plain_value, value)
            self.assertTrue(np.array_equal(plain_gradient, gradient))

    def test_single_stage_alm_and_hard_only_single_keepout_scan(self):
        """Single-stage ALM runs one keep-out scan per eval; hard-only skips smooth work."""
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            packet, volume = _real_packet(directory, banana_symmetry=True)
            for backend in ("point_cloud", "sdf"):
                with self.subTest(backend=backend):
                    sub = directory / backend
                    sub.mkdir()
                    args, _ = (
                        self._point_cloud_config(sub)
                        if backend == "point_cloud"
                        else self._sdf_config(sub)
                    )
                    args = argparse.Namespace(
                        **{
                            **vars(args),
                            "nphi": 12,
                            "ntheta": 12,
                            "mpol": 3,
                            "ntor": 3,
                            "vol_target": volume,
                        }
                    )
                    spec = _real_spec()
                    config = keepout.keepout_config_from_args(
                        args, stage="single_stage", device=spec
                    )
                    loaded = keepout.load_keepout(config, device=spec)
                    settings = sso.single_stage_settings_from_args(
                        args, packet, loaded, device=spec
                    )
                    problem = sso.build_single_stage_problem(packet, WOUT, settings)
                    hw = problem.hardware_keepout_objective()
                    self.assertIsNotNone(hw)
                    fn_name = (
                        "_point_cloud_shortest_distances"
                        if backend == "point_cloud"
                        else "_sdf_group_min_distances"
                    )
                    orig_scan = getattr(keepout, fn_name)
                    calls = [0]

                    def counted(*a, _orig=orig_scan, _calls=calls, **kw):
                        _calls[0] += 1
                        return _orig(*a, **kw)

                    x0 = problem.x.copy()
                    # ALM path: exactly 1 scan across _row_values + _diagnostics, smooth row active.
                    with mock.patch.object(keepout, fn_name, side_effect=counted):
                        raw = problem.evaluate_alm_raw(x0)
                    self.assertFalse(raw.rejected)
                    self.assertEqual(calls[0], 1)
                    self.assertIn(
                        "hardware_keepout_proxy_min_clearance_by_group_m", raw.diagnostics
                    )

                    # Hard-only path: 1 scan and zero smooth row work.
                    calls[0] = 0
                    x1 = x0.copy()
                    x1[0] += 1.0e-5
                    with (
                        mock.patch.object(keepout, fn_name, side_effect=counted),
                        mock.patch.object(
                            hw,
                            "_smooth_row_value",
                            side_effect=AssertionError(
                                "hard-only path must not compute smooth row"
                            ),
                        ),
                    ):
                        val, _grad = problem.value_and_grad(x1, with_hard_rows=True)
                    self.assertTrue(math.isfinite(val))
                    self.assertEqual(calls[0], 1)


if __name__ == "__main__":
    unittest.main()
