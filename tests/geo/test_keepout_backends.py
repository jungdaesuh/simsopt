"""Keep-out exports, agreements, CLI flags, terms and gradients."""

import argparse
import json
import math
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import constraint_table  # noqa: E402
import keepout  # noqa: E402
import schema  # noqa: E402
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402
from simsopt.geo.surfacerzfourier import SurfaceRZFourier  # noqa: E402

HALF_W = 0.2
HALF_D = 0.1
CORNER_REACH = math.hypot(HALF_W, HALF_D)
SAFETY_M = 0.1
CURVE_DOFS = np.array([3.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.1])
SECOND_DOFS = np.array([3.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.35])


def _curve(dofs=None):
    curve = CurveXYZFourier(8, 1)
    curve.x = np.array(CURVE_DOFS if dofs is None else dofs, dtype=np.float64)
    return curve


def _spec(**overrides):
    values = {
        "tf_current_hard_limit_a": 1000.0,
        "banana_current_hard_limit_a": 1000.0,
        "coil_length_target_m": 2.0,
        "coil_length_hard_limit_m": 3.0,
        "coil_length_min_fraction": 0.5,
        "coil_coil_min_dist_m": 0.5,
        "coil_plasma_min_dist_m": 0.5,
        "channel_width_binormal_m": 2.0 * HALF_W,
        "channel_depth_normal_m": 2.0 * HALF_D,
        "channel_inner_radius_margin_m": 0.25,
        "single_filament_min_bend_radius_m": 0.5,
        "finite_build_numfilaments_n": 2,
        "finite_build_numfilaments_b": 3,
        "finite_build_gapsize_n_m": 0.5,
        "finite_build_gapsize_b_m": 0.5,
        "width_min_m": 0.5,
        "width_max_m": 2.0,
        "poloidal_extent_half_width_rad": 0.5,
        "hardware_keepout_safety_margin_m": SAFETY_M,
        "vacuum_vessel_major_radius_m": 10.0,
        "vacuum_vessel_minor_radius_m": 5.0,
        "tf_coil_count": 16,
        "tf_coil_major_radius_m": 4.0,
        "tf_coil_minor_radius_m": 1.0,
        "winding_surface_major_radius_m": 3.0,
        "winding_minor_radius_m": 2.0,
        "winding_surface_major_radius_min_m": 2.5,
        "winding_surface_major_radius_max_m": 3.5,
        "winding_minor_radius_min_m": 1.5,
        "winding_minor_radius_max_m": 2.5,
        "target_lcfs_search_min_major_radius_m": 2.0,
        "target_lcfs_search_step_m": 0.5,
        "tf_current_default_a": -1000.0,
        "banana_current_default_a": 1000.0,
        "volume_target_m3": 2.0,
        "toroidal_flux_s": 0.5,
        "pack_width_binormal_m": 0.5,
        "pack_depth_normal_m": 0.5,
    }
    values.update(overrides)
    return constraint_table.DeviceSpec(**values)


def _point_cloud(tmp, groups=None, recorded=None):
    if groups is None:
        groups = {
            "shell": np.array([[3.0, 0.0, 0.35], [4.0, 0.0, 0.0]]),
            "sensor": np.array([[3.0, 0.4, 0.1]]),
        }
    if recorded is None:
        recorded = CORNER_REACH + SAFETY_M
    return schema.write_synthetic_point_cloud_export(
        tmp, groups=groups, recorded_min_distance_m=recorded
    )


def _sdf_shape(kind="sphere", center=(3.0, 0.0, 0.0), size=(0.5, 0.5, 0.5)):
    return schema.SyntheticSdfShape(kind=kind, center_m=center, size_m=size)


def _sdf_export(tmp, shapes=None, safety=0.1, error=0.05):
    if shapes is None:
        shapes = {"sphere": _sdf_shape()}
    return schema.write_synthetic_sdf_export(
        tmp, groups=shapes, safety_margin_m=safety, error_budget_m=error
    )


def _config(path, backend="point_cloud", **overrides):
    values = {
        "backend": backend,
        "export_path": path,
        "glb_path": None,
        "clearance_policy": "validated",
        "required_clearance_m": None,
        "weight": 1000.0,
        "vessel_weight": 1000.0,
        "vessel_clearance_m": SAFETY_M,
        "allow_off_spec": False,
        "agreements": schema.EXPORT_AGREEMENTS,
    }
    values.update(overrides)
    return keepout.KeepoutConfig(**values)


def _loaded_term(path, backend="point_cloud", device=None, curves=None, **overrides):
    device = _spec() if device is None else device
    curves = [_curve()] if curves is None else curves
    loaded = keepout.load_keepout(_config(path, backend=backend, **overrides), device=device)
    term = keepout.build_keepout_term(
        loaded, curves, half_w=device.channel_width_binormal_m / 2.0,
        half_d=device.channel_depth_normal_m / 2.0, winding_r0=lambda: 3.0,
    )
    return loaded, term


def _agreement(key="a" * 64, *, export="synthetic", kind="sdf", default=0.2, values=None, measured="audit"):
    return key, schema.ExportAgreement(
        export=export,
        kind=kind,
        default_required_clearance_m=default,
        in_loop_minus_cad_m=values if values is not None else {"g": 0.0},
        measured_at=measured,
    )


def _write_agreement_file(tmp, entries, name="agreements.json"):
    content = {}
    for key, agreement in entries.items():
        content[key] = {
            "export": agreement.export,
            "kind": agreement.kind,
            "default_required_clearance_m": agreement.default_required_clearance_m,
            "in_loop_minus_cad_m": dict(agreement.in_loop_minus_cad_m),
            "measured_at": agreement.measured_at,
        }
    path = tmp / name
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def _analytic(shape, points):
    offset = np.asarray(points, dtype=np.float64) - np.asarray(shape.center_m, dtype=np.float64)
    if shape.kind == "sphere":
        return np.linalg.norm(offset, axis=1) - float(shape.size_m[0])
    half = np.asarray(shape.size_m, dtype=np.float64)
    outside = np.maximum(np.abs(offset) - half, 0.0)
    inside = np.minimum(np.max(np.abs(offset) - half, axis=1), 0.0)
    return np.linalg.norm(outside, axis=1) + inside


def _channel_corners(curve, winding_r0=3.0):
    """The eight explicit Type KK envelope corners of every station, (8N, 3).

    Computed from the centreline geometry alone, independently of the keep-out
    module's kernels, for the hand-scaled vessel checks.
    """
    gammac = np.asarray(curve.gamma(), dtype=np.float64)
    nxt = np.roll(gammac, -1, axis=0)
    prv = np.roll(gammac, 1, axis=0)
    tangent = (nxt - prv) / np.linalg.norm(nxt - prv, axis=1, keepdims=True)
    phi = np.arctan2(gammac[:, 1], gammac[:, 0])
    axis = np.stack(
        [winding_r0 * np.cos(phi), winding_r0 * np.sin(phi), np.zeros_like(phi)], axis=1
    )
    radial0 = (gammac - axis) / np.linalg.norm(gammac - axis, axis=1, keepdims=True)
    tangential = np.cross(tangent, radial0)
    tangential = tangential / np.linalg.norm(tangential, axis=1, keepdims=True)
    radial = np.cross(tangential, tangent)
    radial = radial / np.linalg.norm(radial, axis=1, keepdims=True)
    half_seg = 0.25 * np.linalg.norm(nxt - prv, axis=1)
    return np.concatenate(
        [
            gammac
            + sweep * half_seg[:, None] * tangent
            + width * HALF_W * tangential
            + depth * HALF_D * radial
            for sweep in (-1.0, 1.0)
            for width in (-1.0, 1.0)
            for depth in (-1.0, 1.0)
        ],
        axis=0,
    )


def _vessel_clearances(corners, *, vessel_r0=10.0, vessel_minor_radius=5.0):
    """Signed corner clearances to the analytic vessel torus, m."""
    radius = np.hypot(corners[:, 0], corners[:, 1])
    tube = np.sqrt((radius - vessel_r0) ** 2 + corners[:, 2] ** 2)
    return vessel_minor_radius - tube


def _write_sparse_sdf(
    tmp,
    stored,
    values,
    *,
    shape=(5, 5, 5),
    spacing=0.1,
    narrow_band=0.3,
    margin=0.2,
    exterior=0.5,
    name="sparse_sdf",
):
    indices = np.asarray(stored, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    payload = tmp / f"{name}.npz"
    np.savez_compressed(payload, sidx=indices, svals=values)
    data_sha = schema.sha256_file(payload)
    manifest = {
        "schema_version": 1,
        "kind": "hardware_sdf",
        "frame": "machine_metres_zup",
        "units": "m",
        "data_file": payload.name,
        "data_sha256": data_sha,
        "safety_margin_m": 0.1,
        "effective_margin_m": margin,
        "narrow_band_m": narrow_band,
        "error_budget_m": {
            "e_sweep_sample_m": 0.05,
            "e_grid_m": 0.0,
            "e_sign_m": 0.0,
            "e_mesh_m": 0.0,
            "e_oracle_mapping_m": 0.0,
            "e_total_m": 0.05,
        },
        "static_hardware_keys": ["g"],
        "groups": [
            {
                "label": "g",
                "origin_m": [0.0, 0.0, 0.0],
                "spacing_m": spacing,
                "shape": list(shape),
                "storage_kind": "sparse_narrow_band_shell",
                "storage_layout": "per_group_sparse_narrow_band_shell_v1",
                "stored_cell_count": int(indices.shape[0]),
                "sparse_indices_key": "sidx",
                "sparse_values_key": "svals",
                "sparse_default_value_m": exterior,
                "effective_margin_m": margin,
                "narrow_band_m": narrow_band,
                "sign_method": "watertight_contains_trimesh_nearest",
            }
        ],
        "provenance": {"glb_sha256": None},
    }
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _taylor(testcase, term, steps=(1.0e-3, 5.0e-4, 2.5e-4), indices=None, row=False, direction=None):
    x0 = np.asarray(term.x, dtype=np.float64).copy()
    if direction is None:
        direction = np.zeros(x0.size)
        if indices is None:
            direction[:] = np.linspace(-1.0, 1.0, x0.size)
        else:
            direction[list(indices)] = np.linspace(-1.0, 1.0, len(indices))
    else:
        direction = np.asarray(direction, dtype=np.float64).copy()
    direction = direction / np.linalg.norm(direction)

    def value():
        return float(term.alm_row()[0] if row else term.J())

    def gradient():
        return np.asarray(term.alm_row()[1] if row else term.dJ(), dtype=np.float64)

    value0 = value()
    predicted = float(gradient() @ direction)
    errors = []
    for step in steps:
        term.x = x0 + step * direction
        value_at_step = value()
        errors.append(abs((value_at_step - value0) / step - predicted))
    term.x = x0
    testcase.assertTrue(np.isfinite(value0))
    testcase.assertTrue(np.isfinite(predicted))
    for error in errors:
        testcase.assertTrue(np.isfinite(error))
    testcase.assertGreater(errors[0], errors[1])
    testcase.assertGreater(errors[1], errors[2])
    testcase.assertGreater(errors[0], 1.5 * errors[2])
    return errors


class TestAgreements(unittest.TestCase):
    def test_export_agreement_validation(self):
        cases = [
            ("export", dict(export="")),
            ("export", dict(export="dir/name")),
            ("export", dict(export="dir\\name")),
            ("kind", dict(kind="mesh")),
            ("default_required_clearance_m", dict(default_required_clearance_m=0.0)),
            ("default_required_clearance_m", dict(default_required_clearance_m=np.inf)),
            ("default_required_clearance_m", dict(default_required_clearance_m=True)),
            ("in_loop_minus_cad_m", dict(in_loop_minus_cad_m={})),
            ("in_loop_minus_cad_m", dict(in_loop_minus_cad_m={"g": np.nan})),
            ("in_loop_minus_cad_m", dict(in_loop_minus_cad_m={1: 0.0})),
            ("measured_at", dict(measured_at="")),
            ("measured_at", dict(measured_at="runs/artifact")),
        ]
        for parameter, override in cases:
            with self.subTest(parameter=parameter, override=override):
                values = {
                    "export": "synthetic",
                    "kind": "sdf",
                    "default_required_clearance_m": 0.2,
                    "in_loop_minus_cad_m": {"g": 0.0},
                    "measured_at": "audit",
                }
                values.update(override)
                if "kind" in override:
                    values["kind"] = override["kind"]
                with self.assertRaisesRegex(ValueError, parameter):
                    schema.ExportAgreement(**values)

    def test_export_agreements_empty_and_read_only(self):
        self.assertEqual(len(schema.EXPORT_AGREEMENTS), 0)
        with self.assertRaises(TypeError):
            schema.EXPORT_AGREEMENTS["a" * 64] = _agreement()[1]
        self.assertIsInstance(schema.EXPORT_AGREEMENTS, type(schema.EXPORT_AGREEMENTS))
        self.assertEqual(schema.KEEPOUT_BACKENDS, ("none", "point_cloud", "sdf"))
        self.assertEqual(schema.CLEARANCE_POLICIES, ("validated", "measured_correction"))

    def test_load_agreement_file_round_trip(self):
        key, agreement = _agreement(values={"g": 0.01, "h": -0.02})
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_agreement_file(Path(tmp), {key: agreement})
            loaded = schema.load_agreement_file(path)
        self.assertEqual(tuple(loaded), (key,))
        self.assertEqual(loaded[key].export, agreement.export)
        self.assertEqual(loaded[key].kind, agreement.kind)
        self.assertEqual(dict(loaded[key].in_loop_minus_cad_m), {"g": 0.01, "h": -0.02})
        with self.assertRaises(TypeError):
            loaded["b" * 64] = agreement

    def test_load_agreement_file_rejects_bad_content(self):
        agreement = _agreement()[1]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            upper = _write_agreement_file(directory, {"A" * 64: agreement}, "upper.json")
            with self.assertRaisesRegex(ValueError, "agreement key"):
                schema.load_agreement_file(upper)
            short = _write_agreement_file(directory, {"abc": agreement}, "short.json")
            with self.assertRaisesRegex(ValueError, "agreement key"):
                schema.load_agreement_file(short)
            missing = directory / "missing.json"
            missing.write_text(json.dumps({"a" * 64: {"export": "x"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing field"):
                schema.load_agreement_file(missing)
            unknown = directory / "unknown.json"
            content = {
                "a" * 64: {
                    "export": "synthetic",
                    "kind": "sdf",
                    "default_required_clearance_m": 0.2,
                    "in_loop_minus_cad_m": {"g": 0.0},
                    "measured_at": "audit",
                    "extra": 1,
                }
            }
            unknown.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown field"):
                schema.load_agreement_file(unknown)
            duplicate = directory / "duplicate.json"
            duplicate.write_text(
                '{"' + "a" * 64 + '": {}, "' + "a" * 64 + '": {}}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                schema.load_agreement_file(duplicate)
            not_object = directory / "array.json"
            not_object.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                schema.load_agreement_file(not_object)

    def test_merge_agreements(self):
        first = dict([_agreement("a" * 64)])
        second = dict([_agreement("b" * 64)])
        merged = schema.merge_agreements(first, second)
        self.assertEqual(set(merged), {"a" * 64, "b" * 64})
        with self.assertRaisesRegex(ValueError, "both"):
            schema.merge_agreements(merged, first)
        with self.assertRaisesRegex(ValueError, "ExportAgreement"):
            schema.merge_agreements({"c" * 64: object()}, {})


class TestFailClosedAgreements(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.tmp = Path(self.temporary.name)
        self.manifest = _sdf_export(self.tmp, shapes={"sphere": _sdf_shape(), "box": _sdf_shape("box", size=(0.2, 0.25, 0.3))})
        self.sha = schema.sha256_file(self.manifest)
        self.device = _spec()

    def test_measured_correction_needs_an_agreement(self):
        config = _config(
            self.manifest,
            backend="sdf",
            clearance_policy="measured_correction",
            allow_off_spec=True,
            required_clearance_m=0.2,
        )
        with self.assertRaisesRegex(ValueError, "no measured agreement"):
            keepout.load_keepout(config, device=self.device)

    def test_required_override_under_validated_needs_an_agreement(self):
        config = _config(self.manifest, backend="sdf", required_clearance_m=0.2)
        with self.assertRaisesRegex(ValueError, "no measured agreement"):
            keepout.load_keepout(config, device=self.device)

    def test_partial_agreement_names_unmeasured_groups(self):
        agreement = _agreement(
            self.sha,
            export="synthetic-sdf",
            default=0.2,
            values={"sphere": 0.01},
        )[1]
        config = _config(self.manifest, backend="sdf", required_clearance_m=0.2)
        with self.assertRaisesRegex(ValueError, "box"):
            keepout.load_keepout(
                config, device=self.device, agreements={self.sha: agreement}
            )

    def test_full_agreement_adds_positive_optimism(self):
        agreement = _agreement(
            self.sha,
            export="synthetic-sdf",
            default=0.2,
            values={"sphere": 0.01, "box": -0.02},
        )[1]
        config = _config(
            self.manifest,
            backend="sdf",
            clearance_policy="measured_correction",
            allow_off_spec=True,
            required_clearance_m=0.2,
        )
        loaded = keepout.load_keepout(
            config, device=self.device, agreements={self.sha: agreement}
        )
        self.assertEqual(loaded.required_clearance_m, 0.2)
        margins = dict(loaded.group_margins_m)
        self.assertAlmostEqual(margins["sphere"], 0.21, places=15)
        self.assertAlmostEqual(margins["box"], 0.2, places=15)
        self.assertEqual(loaded.evidence_status, "EMPIRICAL_REQUIRES_CANDIDATE_CHECK")
        self.assertEqual(loaded.agreement_export, "synthetic-sdf")
        self.assertEqual(loaded.clearance_policy, "measured_correction")

    def test_declared_margins_load_unvalidated_without_override(self):
        config = _config(self.manifest, backend="sdf")
        loaded = keepout.load_keepout(config, device=self.device)
        self.assertIsNone(loaded.required_clearance_m)
        margins = dict(loaded.group_margins_m)
        self.assertAlmostEqual(margins["sphere"], 0.15, places=15)
        self.assertAlmostEqual(margins["box"], 0.15, places=15)
        self.assertEqual(loaded.evidence_status, "UNVALIDATED")
        self.assertIsNone(loaded.agreement_export)

    def test_agreement_kind_must_match_backend(self):
        agreement = _agreement(self.sha, kind="point_cloud", values={"sphere": 0.0, "box": 0.0})[1]
        config = _config(self.manifest, backend="sdf")
        with self.assertRaisesRegex(ValueError, "non-SDF agreement"):
            keepout.load_keepout(config, device=self.device, agreements={self.sha: agreement})


class TestFlags(unittest.TestCase):
    SINGLE_OPTIONS = {
        "--hardware-keepout-backend",
        "--hardware-keepout-json",
        "--hardware-keepout-sdf-manifest",
        "--hardware-keepout-glb",
        "--hardware-keepout-sdf-clearance-policy",
        "--hardware-keepout-agreement-file",
        "--hardware-keepout-required-clearance-mm",
        "--hardware-keepout-weight",
        "--vessel-keepout-weight",
        "--vessel-keepout-clearance",
    }
    STAGE2_OPTIONS = {
        "--hardware-keepout-backend",
        "--hardware-keepout-json",
        "--hardware-keepout-sdf-manifest",
        "--hardware-keepout-glb",
        "--hardware-keepout-weight",
        "--vessel-keepout-weight",
    }

    def _parser(self, stage):
        parser = argparse.ArgumentParser()
        keepout.add_keepout_arguments(parser, stage=stage)
        return parser

    def _option_strings(self, stage):
        return {
            option
            for action in self._parser(stage)._actions
            for option in action.option_strings
            if option.startswith("--") and option != "--help"
        }

    def _args(self, stage, **overrides):
        args = self._parser(stage).parse_args([])
        for name, value in overrides.items():
            setattr(args, name, value)
        return args

    def test_single_stage_option_strings(self):
        self.assertEqual(self._option_strings("single_stage"), self.SINGLE_OPTIONS)

    def test_stage2_option_strings(self):
        self.assertEqual(self._option_strings("stage2"), self.STAGE2_OPTIONS)

    def test_backend_requires_its_file(self):
        device = _spec()
        for stage, backend, flag in (
            ("single_stage", "point_cloud", "--hardware-keepout-json"),
            ("single_stage", "sdf", "--hardware-keepout-sdf-manifest"),
            ("stage2", "point_cloud", "--hardware-keepout-json"),
            ("stage2", "sdf", "--hardware-keepout-sdf-manifest"),
        ):
            with self.subTest(stage=stage, backend=backend):
                with self.assertRaisesRegex(ValueError, flag.replace("--", "")):
                    keepout.keepout_config_from_args(
                        self._args(stage, hardware_keepout_backend=backend),
                        stage=stage,
                        device=device,
                    )

    def test_backend_specific_flags(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            point_cloud = _point_cloud(tmp)
            manifest = _sdf_export(tmp)
            cases = [
                (
                    "single_stage",
                    dict(
                        hardware_keepout_backend="point_cloud",
                        hardware_keepout_json=point_cloud,
                        hardware_keepout_sdf_manifest=manifest,
                    ),
                    "hardware-keepout-sdf-manifest",
                ),
                (
                    "single_stage",
                    dict(
                        hardware_keepout_backend="sdf",
                        hardware_keepout_sdf_manifest=manifest,
                        hardware_keepout_json=point_cloud,
                    ),
                    "hardware-keepout-json",
                ),
                (
                    "single_stage",
                    dict(hardware_keepout_backend="none", hardware_keepout_json=point_cloud),
                    "hardware-keepout-json",
                ),
                (
                    "single_stage",
                    dict(hardware_keepout_backend="none", hardware_keepout_glb=point_cloud),
                    "hardware-keepout-glb",
                ),
                (
                    "stage2",
                    dict(
                        hardware_keepout_backend="point_cloud",
                        hardware_keepout_json=point_cloud,
                        hardware_keepout_sdf_manifest=manifest,
                    ),
                    "hardware-keepout-sdf-manifest",
                ),
                (
                    "stage2",
                    dict(hardware_keepout_backend="sdf", hardware_keepout_json=point_cloud),
                    "hardware-keepout-json",
                ),
            ]
            for stage, overrides, flag in cases:
                with self.subTest(stage=stage, flag=flag):
                    with self.assertRaisesRegex(ValueError, flag):
                        keepout.keepout_config_from_args(
                            self._args(stage, **overrides), stage=stage, device=device
                        )

    def test_backend_none_rejects_policy_and_agreement_file(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            agreement_path = _write_agreement_file(Path(tmp), dict([_agreement()]))
            with self.assertRaisesRegex(ValueError, "clearance-policy"):
                keepout.keepout_config_from_args(
                    self._args(
                        "single_stage",
                        hardware_keepout_backend="none",
                        hardware_keepout_sdf_clearance_policy="measured_correction",
                    ),
                    stage="single_stage",
                    device=device,
                )
            with self.assertRaisesRegex(ValueError, "agreement-file"):
                keepout.keepout_config_from_args(
                    self._args(
                        "single_stage",
                        hardware_keepout_backend="none",
                        hardware_keepout_agreement_file=agreement_path,
                    ),
                    stage="single_stage",
                    device=device,
                )

    def test_measured_correction_requires_allow_off_spec(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            with self.assertRaisesRegex(ValueError, "--allow-off-spec"):
                keepout.keepout_config_from_args(
                    self._args(
                        "single_stage",
                        hardware_keepout_backend="sdf",
                        hardware_keepout_sdf_manifest=manifest,
                        hardware_keepout_sdf_clearance_policy="measured_correction",
                        allow_off_spec=False,
                    ),
                    stage="single_stage",
                    device=device,
                )
            point_cloud = _point_cloud(Path(tmp))
            with self.assertRaisesRegex(ValueError, "point_cloud"):
                keepout.keepout_config_from_args(
                    self._args(
                        "single_stage",
                        hardware_keepout_backend="point_cloud",
                        hardware_keepout_json=point_cloud,
                        hardware_keepout_sdf_clearance_policy="measured_correction",
                        allow_off_spec=True,
                    ),
                    stage="single_stage",
                    device=device,
                )

    def test_vessel_clearance_resolution(self):
        device = _spec()
        args = self._args("single_stage", hardware_keepout_backend="none")
        config = keepout.keepout_config_from_args(args, stage="single_stage", device=device)
        self.assertEqual(config.vessel_clearance_m, SAFETY_M)
        args = self._args(
            "single_stage",
            hardware_keepout_backend="none",
            vessel_keepout_clearance=0.3,
        )
        config = keepout.keepout_config_from_args(args, stage="single_stage", device=device)
        self.assertEqual(config.vessel_clearance_m, 0.3)

    def test_missing_device_raises_naming_device_spec(self):
        for stage in ("single_stage", "stage2"):
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(ValueError, "--device-spec"):
                    keepout.keepout_config_from_args(
                        self._args(stage, hardware_keepout_backend="none"),
                        stage=stage,
                        device=None,
                    )

    def test_stage2_defaults_ignore_single_stage_flags(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            point_cloud = _point_cloud(Path(tmp))
            args = self._args(
                "stage2",
                hardware_keepout_backend="point_cloud",
                hardware_keepout_json=point_cloud,
            )
            config = keepout.keepout_config_from_args(args, stage="stage2", device=device)
        self.assertEqual(config.clearance_policy, "validated")
        self.assertIsNone(config.required_clearance_m)
        self.assertFalse(config.allow_off_spec)
        self.assertEqual(config.vessel_clearance_m, SAFETY_M)
        self.assertEqual(config.export_path, point_cloud)

    def test_weights_and_clearances_are_validated(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            point_cloud = _point_cloud(Path(tmp))
            for name, value in (
                ("hardware_keepout_weight", -1.0),
                ("hardware_keepout_weight", np.nan),
                ("vessel_keepout_weight", -1.0),
                ("vessel_keepout_clearance", 0.0),
                ("hardware_keepout_required_clearance_mm", -1.0),
            ):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        keepout.keepout_config_from_args(
                            self._args(
                                "single_stage",
                                hardware_keepout_backend="point_cloud",
                                hardware_keepout_json=point_cloud,
                                **{name: value},
                            ),
                            stage="single_stage",
                            device=device,
                        )

    def test_agreement_file_is_merged(self):
        device = _spec()
        key, agreement = _agreement()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            point_cloud = _point_cloud(tmp)
            path = _write_agreement_file(tmp, {key: agreement})
            args = self._args(
                "single_stage",
                hardware_keepout_backend="point_cloud",
                hardware_keepout_json=point_cloud,
                hardware_keepout_agreement_file=path,
            )
            config = keepout.keepout_config_from_args(args, stage="single_stage", device=device)
        self.assertEqual(tuple(config.agreements), (key,))


class TestGlbBinding(unittest.TestCase):
    def test_given_glb_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "geometry.glb"
            glb.write_bytes(b"synthetic glb bytes")
            digest = schema.sha256_file(glb)
            binding = schema.verify_glb_binding(digest, glb)
            self.assertTrue(binding.verified)
            self.assertEqual(binding.sha256, digest)
            with self.assertRaisesRegex(ValueError, "does not match"):
                schema.verify_glb_binding("b" * 64, glb)

    def test_absent_glb_is_unverified(self):
        binding = schema.verify_glb_binding("b" * 64, None)
        self.assertFalse(binding.verified)
        self.assertIsNone(binding.sha256)
        binding = schema.verify_glb_binding(None, None)
        self.assertFalse(binding.verified)

    def test_bad_glb_path_or_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "regular file"):
                schema.verify_glb_binding("b" * 64, tmp)
        with self.assertRaisesRegex(ValueError, "64 lowercase"):
            schema.verify_glb_binding("B" * 64, None)
        with self.assertRaisesRegex(ValueError, "64 lowercase"):
            schema.GlbBinding("abc", False)


class TestSyntheticExports(unittest.TestCase):
    def test_point_cloud_export_loads_through_real_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            groups = {
                "shell": np.array([[3.0, 0.0, 0.3], [3.5, 0.0, 0.0]]),
                "sensor": np.array([[3.0, 0.35, 0.1]]),
            }
            path = _point_cloud(tmp, groups=groups)
            loaded = keepout.load_keepout(_config(path), device=_spec())
            self.assertEqual(loaded.groups, ("sensor", "shell"))
            self.assertEqual(loaded.backend, "point_cloud")
            data = loaded.data
            self.assertEqual(data.points.shape, (3, 3))
            self.assertEqual(data.group_index.ends, (1, 3))
            self.assertEqual(data.point_weight, 1.0)
            self.assertFalse(data.points.flags.writeable)
            self.assertEqual(data.group_index.group_for_point(2), "shell")
            self.assertEqual(loaded.export_sha256, schema.sha256_file(path))
            margins = dict(loaded.group_margins_m)
            self.assertAlmostEqual(margins["sensor"], SAFETY_M, places=15)
            self.assertAlmostEqual(margins["shell"], SAFETY_M, places=15)

    def test_sdf_export_loads_and_matches_analytic_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shapes = {
                "sphere": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.4, 0.4, 0.4)),
                "box": _sdf_shape("box", (3.6, 0.1, 0.0), (0.2, 0.3, 0.25)),
            }
            manifest = _sdf_export(tmp, shapes=shapes)
            loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
            self.assertEqual(loaded.groups, ("box", "sphere"))
            margins = dict(loaded.group_margins_m)
            self.assertAlmostEqual(margins["box"], 0.15, places=15)
            self.assertAlmostEqual(margins["sphere"], 0.15, places=15)
            for group in loaded.data.groups:
                grid = group.grid
                origin = group.origin_m
                spacing = group.spacing_m
                shape = shapes[group.label]
                nodes = np.array(
                    [
                        [2, 2, 2],
                        [grid.shape[0] // 2, grid.shape[1] // 2, grid.shape[2] // 2],
                        [grid.shape[0] // 3, grid.shape[1] // 3, grid.shape[2] // 3],
                    ],
                    dtype=int,
                )
                points = origin + nodes * spacing
                expected = _analytic(shape, points)
                values = keepout._sdf_trilinear_numpy(
                    grid, origin, spacing, points, outside_value=float("nan")
                )
                np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
                midpoint = points[0] + 0.5 * spacing * np.array([1.0, 0.0, 0.0])
                interpolated = keepout._sdf_trilinear_numpy(
                    grid, origin, spacing, midpoint[None, :], outside_value=float("nan")
                )[0]
                self.assertLessEqual(abs(interpolated - _analytic(shape, midpoint[None, :])[0]), math.sqrt(3.0) * spacing)

    def test_sdf_manifest_binds_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _sdf_export(tmp)
            content = json.loads(manifest.read_text(encoding="utf-8"))
            data_path = tmp / content["data_file"]
            self.assertEqual(content["data_sha256"], schema.sha256_file(data_path))
            self.assertEqual((tmp / "synthetic_sdf.npz").name, data_path.name)
            with np.load(data_path, allow_pickle=False) as payload:
                self.assertIn("field_0", payload)

    def test_writers_reject_bad_output_directory_and_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaisesRegex(ValueError, "out_dir"):
                schema.write_synthetic_point_cloud_export(
                    missing, groups={"g": np.zeros((1, 3))}, recorded_min_distance_m=1.0
                )
            with self.assertRaisesRegex(ValueError, "groups"):
                schema.write_synthetic_point_cloud_export(
                    Path(tmp), groups={}, recorded_min_distance_m=1.0
                )
            with self.assertRaisesRegex(ValueError, "groups"):
                schema.write_synthetic_sdf_export(
                    Path(tmp), groups={}, safety_margin_m=0.1, error_budget_m=0.05
                )


class TestGradients(unittest.TestCase):
    def _point_penalty_term(self, tmp):
        path = _point_cloud(tmp, groups={"shell": np.array([[3.0, 0.25, 0.25]])})
        return _loaded_term(path)[1]

    def _sdf_penalty_term(self, tmp):
        manifest = _sdf_export(
            tmp,
            shapes={"sphere": _sdf_shape("sphere", (3.02, 0.01, 0.02), (0.45, 0.45, 0.45))},
        )
        return _loaded_term(manifest, backend="sdf")[1]

    def _vessel_term(self):
        return keepout.build_vessel_band_term(
            [_curve()],
            half_w=HALF_W,
            half_d=HALF_D,
            minimum_clearance_m=0.1,
            winding_r0=lambda: 3.0,
            vessel_r0=10.0,
            vessel_minor_radius=5.0,
        )

    def test_point_cloud_penalty_taylor(self):
        with tempfile.TemporaryDirectory() as tmp:
            term = self._point_penalty_term(Path(tmp))
        errors = _taylor(self, term, steps=(5.0e-5, 2.5e-5, 1.25e-5))
        self.assertGreater(errors[0], 1.0e-8)

    def test_point_cloud_row_taylor(self):
        with tempfile.TemporaryDirectory() as tmp:
            term = self._point_penalty_term(Path(tmp))
        errors = _taylor(self, term, row=True)
        self.assertGreater(errors[0], 1.0e-8)

    def test_point_cloud_row_at_two_overlapping_stations(self):
        # A poloidal circle in the xz plane. The point halfway between the
        # first two stations is inside both slabs, nearest their inner faces.
        curve = _curve([3.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0])
        angle = math.pi / 8
        point = [3.0 + 0.27 * math.cos(angle), 0.0, 0.27 * math.sin(angle)]
        margin = 0.04
        term = keepout.CurveHardwareKeepout(
            [curve], [point], CORNER_REACH + margin, 1.0, HALF_W, HALF_D, 3.0
        )
        smooth, gradient, hard, dual = term.alm_row()
        depth = HALF_D - (0.3 - 0.27 * math.cos(angle))
        self.assertAlmostEqual(hard, 1.0 + depth / margin, places=12)
        self.assertEqual(dual, hard)
        # Two equally active faces contribute to the smooth maximum. Their
        # x projections determine the derivative under a rigid translation.
        self.assertAlmostEqual(smooth, hard + term.temperature * math.log(2), places=12)
        self.assertAlmostEqual(gradient[0], -(1.0 + math.cos(2 * angle)) / (2 * margin), places=10)
        self.assertAlmostEqual(term.J(), (margin + depth)**2 / margin**4, places=9)

    def test_sdf_sweep_refinement(self):
        # With eight stations the maximum half-sweep is a_y / sqrt(8).
        # A 5 mm covering radius puts a_y = 0.30 m at subdivision 15.
        device = _spec(channel_width_binormal_m=0.2)
        direction = np.array([.19, -.04, .06, -.43, .11, .021, .77, -.03, -.14])
        direction /= np.linalg.norm(direction)
        for center, radius in (((3.05, 0., .14), .005), ((3.112, .025, .135), .02)):
            with self.subTest(center=center), tempfile.TemporaryDirectory() as tmp:
                sphere = _sdf_shape("sphere", center, (radius,) * 3)
                path = _sdf_export(Path(tmp), {"g": sphere}, safety=.005, error=.005)
                _, term = _loaded_term(path, backend="sdf", device=device)
                for offset in (0., -.002, .002):
                    x = CURVE_DOFS.copy()
                    x[4] += offset
                    term.x = x
                    smooth, gradient, hard, dual = term.alm_row()
                    self.assertEqual(hard, dual)
                    self.assertGreater(hard, 0.)
                    self.assertGreaterEqual(smooth, hard - 1.e-12)
                    self.assertGreater(term.J(), 0.)
                    analytic = np.array([term.dJ() @ direction, gradient @ direction])
                    states = []
                    counts = []
                    step = 1.e-7
                    for sign in (1., -1.):
                        term.x = x + sign * step * direction
                        counts.append(len(term.screen(0)[0]))
                        states.append(np.array([term.J(), term.row_values()[0]]))
                    self.assertEqual(counts[0] != counts[1], offset == 0.)
                    np.testing.assert_allclose(
                        (states[0] - states[1]) / (2 * step), analytic, rtol=2.e-6, atol=2.e-7
                    )

    def test_sdf_screen_decision_is_stable_during_refinement(self):
        # A nine-station ellipse has one longest half-segment. The first
        # plane tests the narrow-band cutoff in a sweep overlap. The
        # second loses one station from the screen at a grid transition.
        device = _spec(channel_width_binormal_m=.06, channel_depth_normal_m=.06)
        n = 9 * 41 * math.sqrt(31 * 61)  # half blend, 41 samples per ring
        narrow = .01 * (1.01 + .6 / math.log(n))
        for q, x0, plane, band in ((14.875, 3.11, 2.8, narrow), (15., 3.080102150915138, 2.991, .04)):
            with self.subTest(q=q), tempfile.TemporaryDirectory() as tmp:
                axis = 2 * q * math.sqrt(2) * .005 / math.sin(2 * math.pi / 9)
                x = np.array([x0, 0., 0., .001, axis, 0., .002, 0., .22])
                curve = CurveXYZFourier(9, 1)
                curve.x = x
                path = _sdf_export(Path(tmp), safety=.005, error=.005)
                manifest = json.loads(path.read_text(encoding="utf-8"))
                distance = 2.55 + np.arange(51) * .02 - plane
                grid = np.broadcast_to(distance[:, None, None], (51, 51, 51))
                data = path.parent / manifest["data_file"]
                np.savez_compressed(data, field_0=grid)
                manifest.update(narrow_band_m=band, data_sha256=schema.sha256_file(data))
                manifest["groups"][0].update(
                    narrow_band_m=band, origin_m=[2.55, -.5, -.5], spacing_m=.02, shape=list(grid.shape)
                )
                path.write_text(json.dumps(manifest), encoding="utf-8")
                _, term = _loaded_term(path, backend="sdf", curves=[curve], device=device)
                values, reached = [], []
                step = 1.e-9
                for delta in (-step, step):
                    state = x.copy()
                    state[[0, 4]] += delta
                    term.x = state
                    smooth, gradient, hard, dual = term.alm_row()
                    self.assertEqual(hard, dual)
                    self.assertGreaterEqual(smooth, hard)
                    if q == 15.:
                        self.assertAlmostEqual(smooth, -.99, places=12)
                    else:
                        self.assertLess(smooth - hard, .01)
                    values.append(smooth)
                    reached.append(np.isfinite(term.screen(0)[1][0]).sum())
                self.assertEqual(reached[0] != reached[1], q == 15.)
                self.assertAlmostEqual((values[1] - values[0]) / (2 * step),
                                       gradient[0] + gradient[4], delta=1.e-5)

    def test_sdf_temperature_counts_swept_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            term = self._sdf_penalty_term(Path(tmp))
        term.row_values()
        n = len(term.screen(0)[0]) * len(term.curves[0].gamma())
        self.assertAlmostEqual(term._temperature, .01 / np.log(n), places=14)

    def test_sdf_screened_samples_contribute_their_bound(self):
        # All N surface samples miss the grid. The smooth bound is
        # -1 + T log(N), constant even as the effective sample count varies.
        far = _curve([30., 0., 0., 0., .302, 0., 0., 0., .1])
        with tempfile.TemporaryDirectory() as tmp:
            path = _sdf_export(Path(tmp), safety=.005, error=.005)
            _, term = _loaded_term(path, backend="sdf", curves=[far])
        smooth, gradient, hard, dual = term.alm_row()
        self.assertAlmostEqual(smooth, -.99, places=13)
        np.testing.assert_allclose(gradient, 0., atol=1.e-12)
        self.assertAlmostEqual(hard, -3., places=13)
        self.assertEqual(dual, hard)

    def test_sdf_temperature_couples_screened_curve(self):
        # Two identical groups have one active witness each. Moving a
        # distant curve can affect their smooth maximum only through T.
        sphere = _sdf_shape("sphere", (3.05, 0.0, 0.14), (0.005,) * 3)
        near, far = _curve(), _curve()
        far.x = np.array([30.0, 0.0, 0.0, 0.0, 0.302, 0.0, 0.0, 0.0, 0.1])
        with tempfile.TemporaryDirectory() as tmp:
            path = _sdf_export(Path(tmp), {"a": sphere, "b": sphere}, safety=0.005, error=0.005)
            _, term = _loaded_term(path, backend="sdf", curves=[near, far],
                                   device=_spec(channel_width_binormal_m=0.2))
        smooth, gradient, hard, _ = term.alm_row()
        self.assertAlmostEqual(smooth, hard + term._temperature * math.log(2), places=12)
        term.screen(-1)
        np.testing.assert_array_equal(term.alm_row()[1], gradient)
        direction = np.zeros_like(term.x)
        direction[np.flatnonzero(term.x == 0.302).item()] = 1.0
        x = term.x.copy()
        term.x = x + 1.e-6 * direction
        plus = term.row_values()[0]
        term.x = x - 1.e-6 * direction
        minus = term.row_values()[0]
        self.assertGreater(gradient @ direction, 0.0)
        self.assertAlmostEqual((plus - minus) / 2.e-6, gradient @ direction, delta=1.e-8)

    def test_sdf_penalty_taylor(self):
        with tempfile.TemporaryDirectory() as tmp:
            term = self._sdf_penalty_term(Path(tmp))
        errors = _taylor(self, term, steps=(1.0e-4, 5.0e-5, 2.5e-5), indices=(0, 3, 6))
        self.assertGreater(errors[0], 1.0e-8)

    def test_sdf_row_taylor(self):
        with tempfile.TemporaryDirectory() as tmp:
            term = self._sdf_penalty_term(Path(tmp))
        errors = _taylor(self, term, indices=(0, 3, 6), row=True)
        self.assertGreater(errors[0], 1.0e-8)

    def test_vessel_penalty_taylor(self):
        errors = _taylor(self, self._vessel_term())
        self.assertGreater(errors[0], 1.0e-8)

    def test_vessel_row_taylor(self):
        errors = _taylor(self, self._vessel_term(), row=True)
        self.assertGreater(errors[0], 1.0e-8)

    def test_point_cloud_penalty_taylor_at_hinge_zero(self):
        half_w = 0.25
        half_d = 0.5
        term = keepout.CurveHardwareKeepout(
            [_curve()],
            np.array([[3.0, 0.0, 0.85]]),
            float(np.hypot(half_w, half_d)) + 0.25,
            1.0,
            half_w,
            half_d,
            3.0,
            clearance_contract=keepout._ClearanceContract(required_gap_m=0.25),
        )
        self.assertEqual(term.per_group_proxy_min_clearance_m()["hardware"], term.margin)
        self.assertEqual(term.J(), 0.0)
        self.assertTrue(np.all(np.asarray(term.dJ()) == 0.0))
        direction = np.zeros(np.asarray(term.x).size)
        direction[6] = 1.0
        errors = _taylor(self, term, direction=direction)
        self.assertGreater(errors[0], 1.0e-8)

    def test_hinge_zero_is_finite(self):
        value = keepout._hinge_sq(jnp.array(0.1), 0.1)
        derivative = jax.grad(lambda x: keepout._hinge_sq(x, 0.1))(jnp.array(0.1))
        self.assertEqual(float(value), 0.0)
        self.assertTrue(np.isfinite(float(derivative)))
        self.assertEqual(float(derivative), 0.0)

    def test_penalty_and_row_play_distinct_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Feasible for the penalty (d = 0.15 m >= margin = 0.1 m) but
            # inside the legacy row reach (margin + margin = 0.2 m), so the
            # smooth row still carries a gradient.
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.35]])})
            _, point_term = _loaded_term(path)
        self.assertEqual(point_term.J(), 0.0)
        self.assertTrue(np.all(np.asarray(point_term.dJ()) == 0.0))
        row = point_term.alm_row()
        self.assertLess(row[0], 0.0)
        self.assertTrue(np.any(row[1] != 0.0))

    def test_threshold_clearance_is_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            point = [[3.0, 0.0, 0.3]]
            path = _point_cloud(tmp, groups={"shell": np.array(point)})
            _, term = _loaded_term(path)
            minimum = term.per_group_proxy_min_clearance_m()["shell"]
            self.assertAlmostEqual(minimum, SAFETY_M, places=12)
            row = term.alm_row()
            self.assertTrue(np.isfinite(row[0]))
            self.assertTrue(np.isfinite(row[2]))
            self.assertTrue(np.isfinite(row[3]))
            self.assertTrue(np.all(np.isfinite(row[1])))
            self.assertTrue(np.isfinite(term.J()))
            self.assertGreaterEqual(term.J(), 0.0)



class TestShortestDistanceFunction(unittest.TestCase):
    def _point_term(self, tmp, groups):
        path = _point_cloud(tmp, groups=groups)
        return _loaded_term(path)

    def _sdf_term(self, tmp, shape):
        manifest = _sdf_export(tmp, shapes={"sphere": shape})
        return _loaded_term(manifest, backend="sdf")

    def _assert_one_function(self, loaded, term):
        per_group = term.per_group_proxy_min_clearance_m()
        row = term.alm_row()
        margins = loaded.group_margins_m
        expected = max(
            (margins[label] - per_group[label]) / term.length_scale_m for label in per_group
        )
        if loaded.backend == "point_cloud":
            expected = max(-1.0, expected)
        self.assertEqual(row[3], expected)
        self.assertEqual(term.proxy_min_clearance_m(), min(per_group.values()))
        self.assertGreaterEqual(row[2], row[3])
        self.assertEqual(row[2], expected)
        fields = keepout.keepout_results_fields(loaded, term)
        self.assertEqual(fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"], min(per_group.values()))
        self.assertEqual(fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"], dict(per_group))
        self.assertTrue(np.all(np.isfinite(row[1])))
        return per_group, row

    def test_point_cloud_feasible_and_infeasible(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            feasible = _point_cloud(tmp, groups={"shell": np.array([[3.0, 0.0, 0.8]])})
            loaded, feasible_term = _loaded_term(feasible)
            per_group, row = self._assert_one_function(loaded, feasible_term)
            self.assertGreater(per_group["shell"], SAFETY_M)
            self.assertLess(row[3], 0.0)
            infeasible = _point_cloud(tmp, groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            loaded, infeasible_term = _loaded_term(infeasible)
            per_group, row = self._assert_one_function(loaded, infeasible_term)
            self.assertLess(per_group["shell"], SAFETY_M)
            self.assertGreater(row[3], 0.0)

    def test_sdf_feasible_and_infeasible(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            loaded, feasible_term = self._sdf_term(tmp, _sdf_shape("sphere", (5.0, 0.0, 0.0), (0.2, 0.2, 0.2)))
            per_group, row = self._assert_one_function(loaded, feasible_term)
            self.assertGreater(per_group["sphere"], 0.15)
            self.assertLessEqual(row[3], 0.0)
            loaded, infeasible_term = self._sdf_term(tmp, _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.5, 0.5, 0.5)))
            per_group, row = self._assert_one_function(loaded, infeasible_term)
            self.assertLess(per_group["sphere"], 0.15)
            self.assertGreater(row[3], 0.0)

    def test_sdf_hardware_inside_channel(self):
        """A small off-centre sphere activates both solvers on dense and sparse grids."""
        # At station zero the channel is centred at (3, 0, 0.1) m and its
        # width, depth and tangent are x, z and y. Only the centre node of
        # this sphere is negative. Its nearest channel face is x = 3.1 m.
        sphere = _sdf_shape("sphere", (3.05, 0.0, 0.14), (0.005,) * 3)
        device = _spec(channel_width_binormal_m=0.2)
        with tempfile.TemporaryDirectory() as tmp:
            path = _sdf_export(Path(tmp), {"g": sphere}, safety=0.005, error=0.005)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            group = manifest["groups"][0]
            with np.load(path.parent / manifest["data_file"]) as payload:
                grid = payload[group.pop("field_key")]
            for sparse in (False, True):
                with self.subTest(sparse=sparse):
                    if sparse:
                        indices = np.argwhere(grid < group["narrow_band_m"])
                        data = path.parent / manifest["data_file"]
                        np.savez_compressed(data, idx=indices, vals=grid[tuple(indices.T)])
                        group.update(
                            storage_kind="sparse_narrow_band_shell",
                            storage_layout="per_group_sparse_narrow_band_shell_v1",
                            stored_cell_count=len(indices), sparse_indices_key="idx",
                            sparse_values_key="vals", sparse_default_value_m=group["narrow_band_m"],
                        )
                        manifest["data_sha256"] = schema.sha256_file(data)
                        path.write_text(json.dumps(manifest), encoding="utf-8")
                    loaded, term = _loaded_term(path, backend="sdf", device=device)
                    minima, row = self._assert_one_function(loaded, term)
                    self.assertAlmostEqual(minima["g"], -0.05, places=12)
                    self.assertAlmostEqual(row[0], 6.0, places=12)
                    # Each of the two equally weighted grids sees a single
                    # hinge of six. There are 4*30 perimeter points plus
                    # the centre on each of 31 or 33 rings at 8 stations.
                    samples = 8 * 121 * 2 / (1 / 31 + 1 / 33)
                    self.assertAlmostEqual(term.J() * samples, 36.0, places=11)
                    direction = np.zeros_like(term.x)
                    direction[0] = 1.0
                    start = term.x.copy()
                    for value, derivative in (
                        (term.J, term.dJ()[0]), (lambda: term.row_values()[0], row[1][0])
                    ):
                        term.x = start + 1e-6 * direction
                        plus = value()
                        term.x = start - 1e-6 * direction
                        minus = value()
                        term.x = start
                        self.assertGreater(derivative, 0.0)
                        self.assertAlmostEqual((plus - minus) / 2e-6, derivative, delta=1e-6)
                    # Crossing the upper face at z = 0.14 m must not add
                    # or drop a positive hinge abruptly.
                    across = []
                    for dz in (-0.06 - 1e-8, -0.06 + 1e-8):
                        trial = start.copy()
                        trial[6] += dz
                        term.x = trial
                        across.append((term.J() * samples, *term.row_values()))
                    np.testing.assert_allclose(*across, rtol=0.0, atol=1e-4)
                    term.x = start - 0.2 * direction
                    self.assertGreater(term.proxy_min_clearance_m(), 0.01)
                    self.assertEqual(term.J(), 0.0)
                    np.testing.assert_array_equal(term.dJ(), 0.0)

    def test_sdf_patch_overrides_enclosed_node_sign(self):
        """A finer patch can add or remove the only interior hardware node."""
        sphere = _sdf_shape("sphere", (3.05, 0.0, 0.14), (0.005,) * 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = _sdf_export(Path(tmp), {"g": sphere}, safety=0.005, error=0.005)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            group = manifest["groups"][0]
            data = path.parent / manifest["data_file"]
            with np.load(data) as payload:
                grid = payload[group["field_key"]]
            group["patches"] = [dict(
                field_key="fine", origin_m=[3.046, -0.004, 0.136], spacing_m=0.004,
                shape=[3, 3, 3],
            )]
            for patch_inside in (False, True):
                with self.subTest(patch_inside=patch_inside):
                    patch = np.full((3, 3, 3), 0.04)
                    patch[1, 1, 1] = -0.005 if patch_inside else 0.04
                    base = np.abs(grid) if patch_inside else grid
                    np.savez_compressed(data, fine=patch, **{group["field_key"]: base})
                    manifest["data_sha256"] = schema.sha256_file(data)
                    path.write_text(json.dumps(manifest), encoding="utf-8")
                    _, term = _loaded_term(path, backend="sdf", device=_spec(channel_width_binormal_m=0.2))
                    self.assertEqual(term.proxy_min_clearance_m() < 0.0, patch_inside)
                    self.assertEqual(term.J() > 0.0, patch_inside)
                    self.assertEqual(term.row_values()[0] > 0.0, patch_inside)

    def test_patch_point_cloud_distance_shifts_every_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            loaded, term = self._point_term(tmp, {"shell": np.array([[3.0, 0.0, 0.12]])})
        baseline_per = dict(term.per_group_proxy_min_clearance_m())
        baseline_row = term.alm_row()
        baseline_fields = keepout.keepout_results_fields(loaded, term)
        original = keepout._point_cloud_shortest_distances
        # Negative: the baseline is infeasible, so the shifted row stays above
        # the -1 out-of-reach floor instead of saturating on it.
        shift = -0.05

        def shifted(*args, **kwargs):
            return original(*args, **kwargs) + shift

        with mock.patch.object(keepout, "_point_cloud_shortest_distances", side_effect=shifted):
            patched_per = dict(term.per_group_proxy_min_clearance_m())
            patched_row = term.alm_row()
            patched_fields = keepout.keepout_results_fields(loaded, term)
        for label in baseline_per:
            self.assertAlmostEqual(patched_per[label], baseline_per[label] + shift, places=12)
            self.assertAlmostEqual(patched_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"][label], baseline_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"][label] + shift, places=12)
        self.assertAlmostEqual(patched_row[3], baseline_row[3] - shift / term.length_scale_m, places=12)
        self.assertAlmostEqual(patched_row[2], baseline_row[2] - shift / term.length_scale_m, places=12)
        self.assertAlmostEqual(patched_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"], baseline_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"] + shift, places=12)

    def test_patch_sdf_distance_shifts_every_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            loaded, term = self._sdf_term(tmp, _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.5, 0.5, 0.5)))
        baseline_per = dict(term.per_group_proxy_min_clearance_m())
        baseline_row = term.alm_row()
        baseline_fields = keepout.keepout_results_fields(loaded, term)
        original = keepout._sdf_group_min_distances
        shift = 0.23

        def shifted(*args, **kwargs):
            return original(*args, **kwargs) + shift

        with mock.patch.object(keepout, "_sdf_group_min_distances", side_effect=shifted):
            patched_per = dict(term.per_group_proxy_min_clearance_m())
            patched_row = term.alm_row()
            patched_fields = keepout.keepout_results_fields(loaded, term)
        for label in baseline_per:
            self.assertAlmostEqual(patched_per[label], baseline_per[label] + shift, places=12)
            self.assertAlmostEqual(patched_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"][label], baseline_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"][label] + shift, places=12)
        self.assertAlmostEqual(patched_row[3], baseline_row[3] - shift / term.length_scale_m, places=12)
        self.assertAlmostEqual(patched_row[2], baseline_row[2] - shift / term.length_scale_m, places=12)
        self.assertAlmostEqual(patched_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"], baseline_fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"] + shift, places=12)

    def test_unreachable_point_cloud_group_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, term = self._point_term(tmp, {"far": np.array([[20.0, 0.0, 0.0]])})
        per_group = term.per_group_proxy_min_clearance_m()
        self.assertTrue(np.isfinite(per_group["far"]))
        self.assertEqual(term.J(), 0.0)
        self.assertTrue(np.all(np.asarray(term.dJ()) == 0.0))
        row = term.alm_row()
        self.assertTrue(np.isfinite(row[0]))
        self.assertTrue(np.all(np.isfinite(row[1])))
        self.assertEqual(row[2], -1.0)
        self.assertEqual(row[3], -1.0)

    def test_unreachable_sdf_group_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, term = self._sdf_term(tmp, _sdf_shape("sphere", (20.0, 0.0, 0.0), (0.2, 0.2, 0.2)))
        self.assertTrue(np.isfinite(term.per_group_proxy_min_clearance_m()["sphere"]))
        self.assertEqual(term.J(), 0.0)
        self.assertTrue(np.all(np.asarray(term.dJ()) == 0.0))
        row = term.alm_row()
        self.assertTrue(np.isfinite(row[2]))
        self.assertTrue(np.isfinite(row[3]))
        self.assertEqual(row[2], row[3])

    def test_unreachable_vessel_group_is_zero(self):
        term = keepout.build_vessel_band_term(
            [_curve()],
            half_w=HALF_W,
            half_d=HALF_D,
            minimum_clearance_m=0.1,
            winding_r0=lambda: 3.0,
            vessel_r0=30.0,
            vessel_minor_radius=40.0,
        )
        self.assertGreater(term.proxy_min_clearance_m(), 0.1)
        self.assertEqual(term.J(), 0.0)
        self.assertTrue(np.all(np.asarray(term.dJ()) == 0.0))
        self.assertTrue(np.isfinite(term.alm_row()[2]))

    def test_all_point_cloud_groups_beyond_reach_floor_at_minus_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            groups = {
                "a": np.array([[3.0, 0.0, 5.0]]),
                "b": np.array([[3.0, 5.0, 0.0]]),
            }
            _, term = self._point_term(Path(tmp), groups)
        self.assertEqual(term.J(), 0.0)
        row = term.alm_row()
        self.assertEqual(row[2], -1.0)
        self.assertEqual(row[3], -1.0)

    def test_point_cloud_full_scan_agrees_bit_for_bit(self):
        groups = {
            "inside": np.array([[3.0, 0.10, 0.10], [2.95, 0.0, 0.05]]),
            "near": np.array([[3.0, 0.0, 0.12]]),
            "mid": np.array([[3.0, 0.0, 0.45]]),
            "far_a": np.array([[3.0, 0.0, 5.0]]),
            "far_b": np.array([[3.0, 5.0, 0.0]]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            loaded, term = self._point_term(Path(tmp), groups)
        winding = term.live_winding_r0()
        reference = {}
        for label in sorted(groups):
            best = np.inf
            for curve in term.curves:
                gammac = np.asarray(curve.gamma(), dtype=np.float64)
                distances = keepout._point_cloud_signed_distance_numpy(
                    gammac,
                    np.asarray(groups[label], dtype=np.float64),
                    HALF_W,
                    HALF_D,
                    winding,
                )
                best = min(best, float(np.min(distances)))
            reference[label] = best
        self.assertEqual(dict(term.per_group_proxy_min_clearance_m()), reference)
        self.assertEqual(term.proxy_min_clearance_m(), min(reference.values()))
        row = term.alm_row()
        expected = max(-1.0, max(
            (loaded.group_margins_m[label] - reference[label]) / term.length_scale_m
            for label in reference
        ))
        self.assertEqual(row[2], expected)
        self.assertEqual(row[3], expected)
        self.assertGreater(reference["far_a"], term.margin + term.length_scale_m)

    def test_one_point_and_many_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            groups = {
                "a": np.array([[3.0, 0.0, 0.12]]),
                "b": np.array([[3.0, 0.6, 0.1]]),
                "c": np.array([[2.0, 0.0, 0.1]]),
                "d": np.array([[4.0, 0.0, 0.1]]),
            }
            loaded, term = self._point_term(tmp, groups)
            self.assertEqual(loaded.groups, ("a", "b", "c", "d"))
            per_group, _ = self._assert_one_function(loaded, term)
            self.assertEqual(len(per_group), 4)


class TestLegacyMarginScale(unittest.TestCase):
    """The builders use the donor's legacy margin normalization."""

    def test_point_cloud_row_and_penalty_are_margin_normalized(self):
        offset = 0.22
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(
                Path(tmp), groups={"shell": np.array([[3.0 + offset, 0.0, 0.1]])}
            )
            _, term = _loaded_term(path)
        # The point lies on the outboard binormal axis, inside the station slab
        # and closer to the width face than the depth face, so its signed
        # distance is exactly offset - half_w.
        d_hand = offset - HALF_W
        margin = term.margin
        self.assertAlmostEqual(term.length_scale_m, margin, places=15)
        self.assertEqual(term.normalization_version, "legacy_margin_v0")
        per_group = term.per_group_proxy_min_clearance_m()
        self.assertAlmostEqual(per_group["shell"], d_hand, places=12)
        row = term.alm_row()
        expected = (margin - per_group["shell"]) / margin
        self.assertEqual(row[2], expected)
        self.assertEqual(row[3], expected)
        self.assertAlmostEqual(row[0], expected, places=12)
        # A fixed 1.0 m contract would report (margin - d) / 1.0 instead.
        self.assertNotAlmostEqual(row[2], margin - per_group["shell"], places=3)
        penalty = (margin - per_group["shell"]) ** 2 / margin**4
        self.assertAlmostEqual(term.J(), penalty, places=10)
        self.assertTrue(np.all(np.isfinite(np.asarray(term.dJ()))))

    def test_sdf_row_is_group_margin_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(
                Path(tmp),
                shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.8), (0.5, 0.5, 0.5))},
            )
            loaded, term = _loaded_term(manifest, backend="sdf")
        margin = loaded.group_margins_m["sphere"]
        self.assertAlmostEqual(margin, 0.15, places=12)
        self.assertEqual(term.normalization_version, "legacy_margin_v0")
        # The top-centre channel sample is 0.6 m from the sphere centre and the
        # sphere radius is 0.5 m, so its signed distance is 0.1 m.
        d = term.per_group_proxy_min_clearance_m()["sphere"]
        self.assertAlmostEqual(d, 0.1, places=12)
        row = term.alm_row()
        expected = (margin - d) / margin
        self.assertEqual(row[2], expected)
        self.assertEqual(row[3], expected)
        self.assertAlmostEqual(row[0], expected, places=12)
        self.assertNotAlmostEqual(row[2], margin - d, places=3)

    def test_vessel_row_and_penalty_use_corner_samples_over_d_min(self):
        term = keepout.build_vessel_band_term(
            [_curve()],
            half_w=HALF_W,
            half_d=HALF_D,
            minimum_clearance_m=0.1,
            winding_r0=lambda: 3.0,
            vessel_r0=10.0,
            vessel_minor_radius=5.0,
        )
        clearances = _vessel_clearances(_channel_corners(_curve()))
        d_min = 0.1
        expected_min = float(np.min(clearances))
        expected_row = (d_min - expected_min) / d_min
        expected_penalty = float(
            np.mean(np.maximum(d_min - clearances, 0.0) ** 2) / d_min**2
        )
        self.assertEqual(term.normalization_version, "legacy_margin_v0")
        self.assertAlmostEqual(term.length_scale_m, d_min, places=15)
        self.assertAlmostEqual(term.proxy_min_clearance_m(), expected_min, places=12)
        row = term.alm_row()
        self.assertAlmostEqual(row[2], expected_row, places=12)
        self.assertAlmostEqual(row[3], expected_row, places=12)
        self.assertGreaterEqual(row[0], expected_row)
        self.assertLessEqual(row[0], expected_row + 0.01)
        self.assertAlmostEqual(term.J(), expected_penalty, places=10)
        # The contract-only station-enclosure bound is a different map; using
        # it for the row moves the value by more than the test tolerance.
        enclosure = np.asarray(
            keepout._vessel_station_enclosure(
                jnp.asarray(np.asarray(_curve().gamma(), dtype=np.float64)),
                HALF_W,
                HALF_D,
                3.0,
                10.0,
                5.0,
            )[0]
        )
        enclosure_row = (d_min - float(np.min(enclosure))) / d_min
        self.assertNotAlmostEqual(enclosure_row, expected_row, places=6)

    def test_builders_return_legacy_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            point_path = _point_cloud(
                tmp, groups={"shell": np.array([[3.0, 0.0, 0.35]])}
            )
            _, point_term = _loaded_term(point_path)
            manifest = _sdf_export(tmp)
            _, sdf_term = _loaded_term(manifest, backend="sdf")
        vessel_term = keepout.build_vessel_band_term(
            [_curve()],
            half_w=HALF_W,
            half_d=HALF_D,
            minimum_clearance_m=0.1,
            winding_r0=lambda: 3.0,
            vessel_r0=10.0,
            vessel_minor_radius=5.0,
        )
        for term in (point_term, sdf_term, vessel_term):
            with self.subTest(term=type(term).__name__):
                self.assertEqual(term.normalization_version, "legacy_margin_v0")
        self.assertAlmostEqual(point_term.length_scale_m, point_term.margin, places=15)
        self.assertAlmostEqual(vessel_term.length_scale_m, 0.1, places=15)
        for field in sdf_term.group_fields:
            self.assertAlmostEqual(field["length_scale"], field["margin"], places=15)


class TestContractBranchesStayFixedScale(unittest.TestCase):
    """The kept contract branches retain the fixed-scale behavior."""

    def test_sdf_contract_uses_fixed_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(
                Path(tmp),
                shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.8), (0.5, 0.5, 0.5))},
            )
            loaded = keepout.load_keepout(
                _config(manifest, backend="sdf"), device=_spec()
            )
        legacy = keepout.CurveHardwareSdfKeepout(
            [_curve()], loaded.data, HALF_W, HALF_D, 3.0, clearance_contract=None
        )
        contract = keepout._ClearanceContract(required_gap_m=0.2, length_scale_m=1.0)
        fixed = keepout.CurveHardwareSdfKeepout(
            [_curve()], loaded.data, HALF_W, HALF_D, 3.0, clearance_contract=contract
        )
        d = fixed.per_group_proxy_min_clearance_m()["sphere"]
        margin = fixed.group_fields[0]["margin"]
        row = fixed.alm_row()
        self.assertEqual(fixed.normalization_version, "fixed_scale_v1")
        self.assertEqual(fixed.length_scale_m, 1.0)
        self.assertEqual(row[2], (margin - d) / 1.0)
        self.assertEqual(row[3], row[2])
        self.assertAlmostEqual(fixed.J() / legacy.J(), (margin / 1.0) ** 2, places=10)

    def test_vessel_contract_uses_enclosure_and_fixed_scale(self):
        legacy = keepout.build_vessel_band_term(
            [_curve()],
            half_w=HALF_W,
            half_d=HALF_D,
            minimum_clearance_m=0.1,
            winding_r0=lambda: 3.0,
            vessel_r0=10.0,
            vessel_minor_radius=5.0,
        )
        contract = keepout._ClearanceContract(required_gap_m=0.2, length_scale_m=1.0)
        fixed = keepout.CurveVesselWallBand(
            [_curve()],
            HALF_W,
            HALF_D,
            0.1,
            3.0,
            10.0,
            5.0,
            clearance_contract=contract,
        )
        d = fixed.per_group_proxy_min_clearance_m()["vessel"]
        row = fixed.alm_row()
        self.assertEqual(fixed.normalization_version, "fixed_scale_v1")
        self.assertEqual(fixed.length_scale_m, 1.0)
        self.assertEqual(row[2], (fixed.margin - d) / 1.0)
        self.assertEqual(row[3], row[2])
        # The contract branch keeps the station-enclosure lower bound, not the
        # legacy corner minimum.
        self.assertLess(d, legacy.proxy_min_clearance_m())
        clearances = _vessel_clearances(_channel_corners(_curve()))
        expected_penalty = float(
            np.mean(np.maximum(fixed.margin - clearances, 0.0) ** 2) / 1.0**2
        )
        self.assertAlmostEqual(fixed.J(), expected_penalty, places=10)


class TestFiniteInfeasible(unittest.TestCase):
    def test_coil_inside_sdf_is_finite_and_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp), shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.5, 0.5, 0.5))})
            _, term = _loaded_term(manifest, backend="sdf")
            row = term.alm_row()
            self.assertTrue(np.isfinite(row[2]))
            self.assertGreater(row[2], 0.0)
            self.assertTrue(np.isfinite(row[0]))
            self.assertTrue(np.all(np.isfinite(row[1])))

    def test_nan_geometry_raises_without_moving_dofs(self):
        curve = _curve()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = _point_cloud(tmp, groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            loaded = keepout.load_keepout(_config(path), device=_spec())
        bad = np.array(CURVE_DOFS, dtype=np.float64)
        bad[0] = np.nan
        curve.x = bad
        before = np.asarray(curve.x, dtype=np.float64).copy()
        with self.assertRaisesRegex(ValueError, "curves"):
            keepout.build_keepout_term(
                loaded, [curve], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            )
        np.testing.assert_array_equal(np.asarray(curve.x), before)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = _point_cloud(tmp, groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            bad_points = Path(tmp) / "bad_cloud.json"
            content = json.loads(path.read_text(encoding="utf-8"))
            content["groups"][0]["points"][0][0] = "not-a-number"
            bad_points.write_text(json.dumps(content), encoding="utf-8")
            curve.x = CURVE_DOFS
            before = np.asarray(curve.x, dtype=np.float64).copy()
            with self.assertRaisesRegex(ValueError, "points"):
                keepout.load_keepout(_config(bad_points), device=_spec())
            np.testing.assert_array_equal(np.asarray(curve.x), before)


class TestSparseSdfInterior(unittest.TestCase):
    def _load(self, manifest):
        loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
        return loaded.data.groups[0].grid

    def test_enclosed_component_is_filled(self):
        stored = [(1, 2, 2), (3, 2, 2), (2, 1, 2), (2, 3, 2), (2, 2, 1), (2, 2, 3), (0, 2, 2)]
        values = [-0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, values)
            grid = self._load(manifest)
        self.assertEqual(grid[2, 2, 2], -0.3)
        self.assertEqual(grid[4, 4, 4], 0.5)

    def test_boundary_component_stays_exterior(self):
        stored = [(2, 2, 2), (0, 0, 0)]
        values = [-0.1, -0.1]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, values)
            grid = self._load(manifest)
        self.assertEqual(grid[2, 2, 2], -0.1)
        self.assertEqual(grid[0, 2, 2], 0.5)

    def test_mixed_sign_neighbourhood_raises(self):
        stored = [(1, 2, 2), (3, 2, 2)]
        values = [-0.1, 0.1]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, values)
            with self.assertRaisesRegex(ValueError, "contradicts its own sign"):
                self._load(manifest)

    def test_sparse_loader_rejects_bad_layout(self):
        stored = [(2, 2, 2), (0, 0, 0)]
        values = [-0.1, -0.1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _write_sparse_sdf(tmp, stored, values, spacing=0.4, narrow_band=0.3)
            with self.assertRaisesRegex(ValueError, "finer"):
                self._load(manifest)
            manifest = _write_sparse_sdf(tmp, stored, values, name="duplicate")
            content = json.loads(manifest.read_text(encoding="utf-8"))
            content["groups"][0]["stored_cell_count"] = 1
            manifest.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stored_cell_count"):
                self._load(manifest)


class TestOutOfGrid(unittest.TestCase):
    def test_numpy_and_jax_agree_on_sentinel_and_inside(self):
        grid = np.array(
            [
                [[-0.5, -0.4], [0.1, 0.2]],
                [[0.0, 0.3], [0.4, 0.5]],
            ],
            dtype=np.float64,
        )
        origin = np.array([0.0, 0.0, 0.0])
        spacing = 0.5
        outside = 7.0
        points = np.array([[10.0, 10.0, 10.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
        numpy_value = keepout._sdf_trilinear_numpy(grid, origin, spacing, points, outside)
        jax_value = np.asarray(
            keepout._sdf_trilinear(jnp.asarray(grid), jnp.asarray(origin), spacing, jnp.asarray(points), outside)
        )
        np.testing.assert_array_equal(numpy_value, jax_value)
        self.assertEqual(numpy_value[0], outside)
        self.assertEqual(numpy_value[1], grid[0, 0, 0])
        self.assertEqual(numpy_value[2], grid[-1, -1, -1])
        numpy_inside = keepout._sdf_inside(numpy_value)
        jax_inside = np.asarray(keepout._sdf_inside(jax_value))
        np.testing.assert_array_equal(numpy_inside, jax_inside)
        self.assertFalse(bool(numpy_inside[0]))
        self.assertTrue(bool(numpy_inside[1]))
        zero_value = keepout._sdf_trilinear_numpy(
            grid, origin, spacing, np.array([[0.0, 0.0, 0.5]]), outside
        )
        if zero_value[0] == 0.0:
            self.assertFalse(bool(keepout._sdf_inside(zero_value)[0]))

    def test_exact_cell_value_zero_is_outside(self):
        grid = np.zeros((2, 2, 2))
        value = keepout._sdf_trilinear_numpy(
            grid, np.zeros(3), 0.5, np.array([[0.0, 0.0, 0.0]]), -1.0
        )
        self.assertEqual(value[0], 0.0)
        self.assertFalse(bool(keepout._sdf_inside(value)[0]))

    def test_out_of_grid_sentinel_is_finite_in_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp), shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.2, 0.2, 0.2))})
            loaded, term = _loaded_term(manifest, backend="sdf", curves=[_curve(dofs=np.array([30.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.1]))])
        row = term.alm_row()
        self.assertTrue(np.isfinite(row[2]))
        self.assertTrue(np.isfinite(row[3]))
        self.assertGreater(term.proxy_min_clearance_m(), 0.0)


class TestDistinctNames(unittest.TestCase):
    def test_two_terms_over_same_curves_follow_dofs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            loaded = keepout.load_keepout(_config(path), device=_spec())
        curves = [_curve()]
        first = keepout.build_keepout_term(
            loaded, curves, half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
        )
        second = keepout.build_keepout_term(
            loaded, curves, half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
        )
        self.assertNotEqual(first.name, second.name)
        value = first.J()
        self.assertEqual(second.J(), value)
        moved = np.array(CURVE_DOFS, dtype=np.float64)
        moved[2] += 0.02
        curves[0].x = moved
        new_value = first.J()
        self.assertEqual(second.J(), new_value)
        self.assertNotEqual(value, new_value)
        fresh = keepout.build_keepout_term(
            loaded, curves, half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
        )
        self.assertEqual(fresh.J(), new_value)


class TestResultsFields(unittest.TestCase):
    KEY_SET = {
        "HARDWARE_KEEPOUT_BACKEND",
        "HARDWARE_KEEPOUT_EXPORT_SHA256",
        "HARDWARE_KEEPOUT_GLB_SHA256",
        "HARDWARE_KEEPOUT_GLB_VERIFIED",
        "HARDWARE_SDF_CLEARANCE_POLICY",
        "HARDWARE_SDF_EVIDENCE_STATUS",
        "HARDWARE_KEEPOUT_REQUIRED_CLEARANCE_M",
        "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M",
        "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M",
    }

    def test_none_backend_fields(self):
        fields = keepout.keepout_results_fields(None, None)
        self.assertEqual(set(fields), self.KEY_SET)
        self.assertEqual(fields["HARDWARE_KEEPOUT_BACKEND"], "none")
        for key in self.KEY_SET - {"HARDWARE_KEEPOUT_BACKEND"}:
            self.assertIsNone(fields[key])

    def test_point_cloud_fields_are_path_free_and_proxy_labelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            loaded, term = _loaded_term(path)
        fields = keepout.keepout_results_fields(loaded, term)
        self.assertEqual(set(fields), self.KEY_SET)
        self.assertEqual(fields["HARDWARE_KEEPOUT_BACKEND"], "point_cloud")
        self.assertIn("PROXY", "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M")
        self.assertIn("PROXY", "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M")
        self.assertEqual(fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"], term.proxy_min_clearance_m())
        self.assertEqual(fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"], dict(term.per_group_proxy_min_clearance_m()))
        text = json.dumps(fields)
        self.assertNotIn("/", text)
        self.assertNotIn("\\", text)
        self.assertNotIn(str(Path.home()), text)

    def test_sdf_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            loaded, term = _loaded_term(manifest, backend="sdf")
        fields = keepout.keepout_results_fields(loaded, term)
        self.assertEqual(fields["HARDWARE_KEEPOUT_BACKEND"], "sdf")
        self.assertEqual(fields["HARDWARE_SDF_EVIDENCE_STATUS"], "UNVALIDATED")
        self.assertEqual(fields["HARDWARE_SDF_CLEARANCE_POLICY"], "validated")
        self.assertIsNone(fields["HARDWARE_KEEPOUT_GLB_SHA256"])
        self.assertFalse(fields["HARDWARE_KEEPOUT_GLB_VERIFIED"])
        json.dumps(fields)

    def test_glb_fields_when_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glb = tmp / "geometry.glb"
            glb.write_bytes(b"glb payload")
            manifest = _sdf_export(tmp)
            content = json.loads(manifest.read_text(encoding="utf-8"))
            content["provenance"]["glb_sha256"] = schema.sha256_file(glb)
            manifest.write_text(json.dumps(content), encoding="utf-8")
            digest = schema.sha256_file(glb)
            loaded = keepout.load_keepout(
                _config(manifest, backend="sdf", glb_path=glb), device=_spec()
            )
        self.assertTrue(loaded.glb.verified)
        self.assertEqual(loaded.glb.sha256, digest)
        fields = keepout.keepout_results_fields(loaded, None)
        self.assertTrue(fields["HARDWARE_KEEPOUT_GLB_VERIFIED"])
        self.assertEqual(fields["HARDWARE_KEEPOUT_GLB_SHA256"], loaded.glb.sha256)


class TestValidInputContract(unittest.TestCase):
    def setUp(self):
        self.curve = _curve()
        self.before = np.asarray(self.curve.x, dtype=np.float64).copy()

    def _assert_invalid(self, parameter, call):
        with self.assertRaisesRegex(ValueError, parameter):
            call()
        np.testing.assert_array_equal(np.asarray(self.curve.x), self.before)

    def test_rule_1_real_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._assert_invalid(
                "groups",
                lambda: schema.write_synthetic_point_cloud_export(
                    tmp, groups={"g": np.array([["1", "2", "3"]])}, recorded_min_distance_m=1.0
                ),
            )
            path = _point_cloud(tmp)
            loaded = keepout.load_keepout(_config(path), device=_spec())
            self._assert_invalid(
                "half_w",
                lambda: keepout.build_keepout_term(
                    loaded, [self.curve], half_w=np.complex128(0.2 + 0.0j),
                    half_d=HALF_D, winding_r0=lambda: 3.0,
                ),
            )
            self._assert_invalid(
                "weight",
                lambda: keepout.KeepoutConfig(
                    "point_cloud", path, None, "validated", None, True, 1.0,
                    SAFETY_M, False, {},
                ),
            )

    def test_rule_2_finite_values(self):
        self._assert_invalid(
            "recorded_min_distance_m",
            lambda: schema.write_synthetic_point_cloud_export(
                Path("."), groups={"g": np.zeros((1, 3))}, recorded_min_distance_m=np.nan
            ),
        )
        self._assert_invalid(
            r"center_m\[0\]",
            lambda: schema.SyntheticSdfShape("sphere", (np.inf, 0.0, 0.0), (0.2, 0.2, 0.2)),
        )

    def test_rule_3_threshold_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            loaded = keepout.load_keepout(_config(path), device=_spec())
            for name, value in (("half_w", 0.0), ("half_w", 1.0e7), ("half_d", -0.1)):
                with self.subTest(name=name, value=value):
                    self._assert_invalid(
                        name,
                        lambda name=name, value=value: keepout.build_keepout_term(
                            loaded, [self.curve], half_w=value if name == "half_w" else HALF_W,
                            half_d=value if name == "half_d" else HALF_D, winding_r0=lambda: 3.0,
                        ),
                    )
            self._assert_invalid(
                "vessel_clearance_m",
                lambda: keepout.KeepoutConfig(
                    "point_cloud", path, None, "validated", None, 1.0, 1.0, 0.0, False, {}
                ),
            )
            self._assert_invalid(
                "required_clearance_m",
                lambda: keepout.KeepoutConfig(
                    "point_cloud", path, None, "validated", 0.0, 1.0, 1.0, SAFETY_M, False, {}
                ),
            )

    def test_rule_5_nonempty_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            loaded = keepout.load_keepout(_config(path), device=_spec())
            self._assert_invalid(
                "curves",
                lambda: keepout.build_keepout_term(
                    loaded, [], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
                ),
            )
            self._assert_invalid(
                "groups",
                lambda: schema.write_synthetic_sdf_export(
                    Path(tmp), groups={}, safety_margin_m=0.1, error_budget_m=0.05
                ),
            )

    def test_rule_6_paths_and_digests(self):
        self._assert_invalid(
            "path",
            lambda: schema.sha256_file("/nonexistent/keepout.json"),
        )
        self._assert_invalid(
            "path",
            lambda: schema.load_agreement_file("/nonexistent/agreements.json"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._assert_invalid(
                "export_path",
                lambda: keepout.KeepoutConfig(
                    "point_cloud", tmp / "missing.json", None, "validated", None,
                    1.0, 1.0, SAFETY_M, False, {},
                ),
            )
        with self.assertRaisesRegex(ValueError, "64 lowercase"):
            schema._checked_sha256("digest", "A" * 64)
        with self.assertRaisesRegex(ValueError, "64 lowercase"):
            schema._checked_sha256("digest", "abc")

    def test_rule_7_message_names_parameter_and_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            loaded = keepout.load_keepout(_config(path), device=_spec())
            with self.assertRaisesRegex(ValueError, r"half_w.*0\.0"):
                keepout.build_keepout_term(
                    loaded, [self.curve], half_w=0.0, half_d=HALF_D, winding_r0=lambda: 3.0
                )
            np.testing.assert_array_equal(np.asarray(self.curve.x), self.before)
            with self.assertRaisesRegex(ValueError, r"weight.*-1\.0"):
                keepout.KeepoutConfig(
                    "point_cloud", path, None, "validated", None, -1.0, 1.0,
                    SAFETY_M, False, {},
                )

    def test_live_winding_r0(self):
        plain = _curve()
        self.assertEqual(keepout.live_winding_r0([plain], 17.0), 17.0)
        surface = SurfaceRZFourier(
            nfp=1,
            stellsym=True,
            mpol=1,
            ntor=0,
            quadpoints_phi=np.linspace(0.0, 1.0, 4, endpoint=False),
            quadpoints_theta=np.linspace(0.0, 1.0, 4, endpoint=False),
        )
        surface.set_rc(0, 0, 3.0)
        surface.set_rc(1, 0, 0.5)
        cws = CurveCWSFourierCPP(8, 0, surface, G=0, H=1)
        self.assertEqual(keepout.live_winding_r0([cws], 17.0), 3.0)
        self.assertEqual(keepout._realized_cws_winding_radii([cws]), (3.0, 0.5))
        self.assertIsNone(keepout._realized_cws_winding_radii([plain]))

    def test_live_winding_radius_on_cws_surface(self):
        surface = SurfaceRZFourier(
            nfp=1,
            stellsym=True,
            mpol=1,
            ntor=0,
            quadpoints_phi=np.linspace(0.0, 1.0, 4, endpoint=False),
            quadpoints_theta=np.linspace(0.0, 1.0, 4, endpoint=False),
        )
        surface.set_rc(0, 0, 3.0)
        surface.set_rc(1, 0, 0.5)
        cws = CurveCWSFourierCPP(8, 0, surface, G=0, H=1)
        with tempfile.TemporaryDirectory() as tmp:
            point = cws.gamma()[0] + np.array([0.0, 0.0, 0.15])
            path = _point_cloud(Path(tmp), groups={"shell": np.array([point])})
            loaded = keepout.load_keepout(_config(path), device=_spec())
        self.assertEqual(keepout.live_winding_r0([cws], 3.0), 3.0)
        term = keepout.build_keepout_term(
            loaded, [cws], half_w=HALF_W, half_d=HALF_D,
            winding_r0=lambda: keepout.live_winding_r0([cws], 3.0),
        )
        value = term.J()
        gradient = np.asarray(term.dJ())
        self.assertEqual(gradient.shape, np.asarray(term.x).shape)
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.isfinite(value))
        surface.set_rc(0, 0, 3.01)
        self.assertEqual(term.live_winding_r0(), 3.01)
        self.assertTrue(np.isfinite(term.J()))
        self.assertTrue(np.all(np.isfinite(np.asarray(term.dJ()))))

    def test_float64_jax_path(self):
        frame = keepout._bracket_frame(jnp.asarray(self.curve.gamma()), 3.0)
        self.assertEqual(frame[0].dtype, np.float64)
        value = keepout._hardware_signed_distances(
            jnp.asarray(self.curve.gamma()),
            jnp.asarray(np.array([[3.0, 0.0, 0.3]])),
            HALF_W,
            HALF_D,
            3.0,
        )
        self.assertEqual(value.dtype, np.float64)


class TestAgreementDefaults(unittest.TestCase):
    def test_negative_optimism_is_valid_and_none_default_allowed(self):
        agreement = schema.ExportAgreement(
            export="synthetic",
            kind="sdf",
            default_required_clearance_m=None,
            in_loop_minus_cad_m={"a": -1.0e-3, "b": 2.0e-3},
            measured_at="audit",
        )
        self.assertIsNone(agreement.default_required_clearance_m)
        self.assertEqual(dict(agreement.in_loop_minus_cad_m), {"a": -1.0e-3, "b": 2.0e-3})
        self.assertNotEqual(agreement, None)

    def test_agreement_mapping_copies_caller_input(self):
        source = {"g": 0.1}
        agreement = schema.ExportAgreement("synthetic", "point_cloud", 0.2, source, "audit")
        source["g"] = 99.0
        self.assertEqual(dict(agreement.in_loop_minus_cad_m), {"g": 0.1})
        with self.assertRaises(TypeError):
            agreement.in_loop_minus_cad_m["h"] = 0.2

    def test_merge_is_read_only_and_preserves_entries(self):
        first_key, first = _agreement("a" * 64, export="one")
        second_key, second = _agreement("b" * 64, export="two", kind="point_cloud")
        merged = schema.merge_agreements({first_key: first}, {second_key: second})
        self.assertIs(merged[first_key], first)
        self.assertIs(merged[second_key], second)
        with self.assertRaises(TypeError):
            merged[first_key] = second


class TestFailClosedPolicyDefaults(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.tmp = Path(self.temporary.name)
        self.manifest = _sdf_export(self.tmp, shapes={"sphere": _sdf_shape(), "box": _sdf_shape("box", size=(0.2, 0.2, 0.2))})
        self.sha = schema.sha256_file(self.manifest)

    def test_validated_uses_agreement_default_when_flag_is_absent(self):
        agreement = _agreement(
            self.sha, export="agreed", default=0.2,
            values={"sphere": 0.01, "box": 0.0},
        )[1]
        loaded = keepout.load_keepout(
            _config(self.manifest, backend="sdf"),
            device=_spec(),
            agreements={self.sha: agreement},
        )
        self.assertEqual(loaded.required_clearance_m, 0.2)
        margins = dict(loaded.group_margins_m)
        self.assertAlmostEqual(margins["sphere"], 0.21, places=15)
        self.assertAlmostEqual(margins["box"], 0.2, places=15)
        self.assertEqual(loaded.agreement_export, "agreed")
        self.assertEqual(loaded.clearance_policy, "validated")

    def test_measured_correction_uses_agreement_default(self):
        agreement = _agreement(
            self.sha, export="agreed", default=0.1,
            values={"sphere": 0.0, "box": 0.0},
        )[1]
        config = _config(
            self.manifest, backend="sdf", clearance_policy="measured_correction",
            allow_off_spec=True,
        )
        loaded = keepout.load_keepout(config, device=_spec(), agreements={self.sha: agreement})
        self.assertEqual(loaded.required_clearance_m, 0.1)
        self.assertEqual(set(dict(loaded.group_margins_m).values()), {0.1})

    def test_negative_optimism_never_reduces_the_margin(self):
        agreement = _agreement(
            self.sha, export="agreed", default=0.2,
            values={"sphere": -0.5, "box": -0.01},
        )[1]
        loaded = keepout.load_keepout(
            _config(self.manifest, backend="sdf", required_clearance_m=0.2),
            device=_spec(),
            agreements={self.sha: agreement},
        )
        margins = dict(loaded.group_margins_m)
        self.assertAlmostEqual(margins["sphere"], 0.2, places=15)
        self.assertAlmostEqual(margins["box"], 0.2, places=15)

    def test_sdf_group_order_follows_sorted_export(self):
        loaded = keepout.load_keepout(_config(self.manifest, backend="sdf"), device=_spec())
        self.assertEqual(loaded.groups, ("box", "sphere"))
        self.assertEqual(tuple(loaded.group_margins_m), ("box", "sphere"))

    def test_point_cloud_required_clearance_authenticates_recorded_distance(self):
        recorded = CORNER_REACH + 0.1
        path = schema.write_synthetic_point_cloud_export(
            self.tmp,
            groups={"g": np.array([[3.0, 0.0, 0.3]])},
            recorded_min_distance_m=recorded,
        )
        loaded = keepout.load_keepout(
            _config(path, required_clearance_m=0.1), device=_spec()
        )
        self.assertAlmostEqual(next(iter(loaded.group_margins_m.values())), 0.1, places=15)
        with self.assertRaisesRegex(ValueError, "recorded_min_distance_m"):
            keepout.load_keepout(_config(path, required_clearance_m=0.2), device=_spec())

    def test_point_cloud_agreement_default_and_kind(self):
        recorded = CORNER_REACH + 0.2
        path = schema.write_synthetic_point_cloud_export(
            self.tmp,
            groups={"g": np.array([[3.0, 0.0, 0.3]])},
            recorded_min_distance_m=recorded,
        )
        sha = schema.sha256_file(path)
        agreement = schema.ExportAgreement(
            export="cloud-audit",
            kind="point_cloud",
            default_required_clearance_m=0.2,
            in_loop_minus_cad_m={"g": 0.01},
            measured_at="audit",
        )
        loaded = keepout.load_keepout(
            _config(path), device=_spec(), agreements={sha: agreement}
        )
        self.assertEqual(loaded.required_clearance_m, 0.2)
        self.assertAlmostEqual(next(iter(loaded.group_margins_m.values())), 0.2, places=15)
        self.assertEqual(loaded.agreement_export, "cloud-audit")
        self.assertEqual(loaded.evidence_status, "EMPIRICAL_REQUIRES_CANDIDATE_CHECK")
        wrong_kind = schema.ExportAgreement(
            export="cloud-audit", kind="sdf", default_required_clearance_m=0.2,
            in_loop_minus_cad_m={"g": 0.0}, measured_at="audit",
        )
        with self.assertRaisesRegex(ValueError, "non-point-cloud"):
            keepout.load_keepout(_config(path), device=_spec(), agreements={sha: wrong_kind})


class TestFlagDefaultsAndConversions(unittest.TestCase):
    def _parser(self, stage):
        parser = argparse.ArgumentParser()
        keepout.add_keepout_arguments(parser, stage=stage)
        return parser

    def test_single_stage_defaults(self):
        args = self._parser("single_stage").parse_args([])
        self.assertEqual(args.hardware_keepout_backend, "none")
        self.assertIsNone(args.hardware_keepout_json)
        self.assertIsNone(args.hardware_keepout_sdf_manifest)
        self.assertIsNone(args.hardware_keepout_glb)
        self.assertEqual(args.hardware_keepout_sdf_clearance_policy, "validated")
        self.assertIsNone(args.hardware_keepout_agreement_file)
        self.assertIsNone(args.hardware_keepout_required_clearance_mm)
        self.assertEqual(args.hardware_keepout_weight, 1000.0)
        self.assertEqual(args.vessel_keepout_weight, 1000.0)
        self.assertIsNone(args.vessel_keepout_clearance)

    def test_stage2_defaults_and_rejected_single_stage_flags(self):
        args = self._parser("stage2").parse_args([])
        self.assertEqual(args.hardware_keepout_backend, "none")
        self.assertEqual(args.hardware_keepout_weight, 1000.0)
        self.assertFalse(hasattr(args, "hardware_keepout_sdf_clearance_policy"))
        self.assertFalse(hasattr(args, "hardware_keepout_agreement_file"))
        self.assertFalse(hasattr(args, "hardware_keepout_required_clearance_mm"))
        self.assertFalse(hasattr(args, "vessel_keepout_clearance"))
        for flag, value in (
            ("--hardware-keepout-sdf-clearance-policy", "validated"),
            ("--hardware-keepout-agreement-file", "a.json"),
            ("--hardware-keepout-required-clearance-mm", "1"),
            ("--vessel-keepout-clearance", "0.1"),
        ):
            with self.subTest(flag=flag):
                with self.assertRaises(SystemExit):
                    self._parser("stage2").parse_args([flag, value])

    def test_required_clearance_mm_conversion_and_range(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            args = self._parser("single_stage").parse_args(
                [
                    "--hardware-keepout-backend", "point_cloud",
                    "--hardware-keepout-json", str(path),
                    "--hardware-keepout-required-clearance-mm", "250",
                ]
            )
            config = keepout.keepout_config_from_args(args, stage="single_stage", device=device)
        self.assertAlmostEqual(config.required_clearance_m, 0.25, places=15)
        for value in ("0", "-1", "1e9", "nan"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    with tempfile.TemporaryDirectory() as tmp:
                        path = _point_cloud(Path(tmp))
                        args = self._parser("single_stage").parse_args(
                            [
                                "--hardware-keepout-backend", "point_cloud",
                                "--hardware-keepout-json", str(path),
                                "--hardware-keepout-required-clearance-mm", value,
                            ]
                        )
                        keepout.keepout_config_from_args(args, stage="single_stage", device=device)

    def test_backend_none_accepts_defaults(self):
        config = keepout.keepout_config_from_args(
            self._parser("single_stage").parse_args([]), stage="single_stage", device=_spec()
        )
        self.assertEqual(config.backend, "none")
        self.assertIsNone(config.export_path)
        self.assertFalse(config.allow_off_spec)
        self.assertEqual(len(config.agreements), 0)

    def test_glb_flag_is_accepted_for_each_loaded_backend(self):
        device = _spec()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glb = tmp / "geometry.glb"
            glb.write_bytes(b"synthetic glb")
            point_cloud = _point_cloud(tmp)
            manifest = _sdf_export(tmp)
            for backend, flag, path in (
                ("point_cloud", "--hardware-keepout-json", point_cloud),
                ("sdf", "--hardware-keepout-sdf-manifest", manifest),
            ):
                with self.subTest(backend=backend):
                    args = self._parser("single_stage").parse_args(
                        [
                            "--hardware-keepout-backend", backend,
                            flag, str(path),
                            "--hardware-keepout-glb", str(glb),
                        ]
                    )
                    config = keepout.keepout_config_from_args(args, stage="single_stage", device=device)
                    self.assertEqual(config.glb_path, glb)

    def test_agreement_file_duplicate_with_code_base_raises(self):
        key, agreement = _agreement()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            point_cloud = _point_cloud(tmp)
            path = _write_agreement_file(tmp, {key: agreement})
            args = self._parser("single_stage").parse_args(
                [
                    "--hardware-keepout-backend", "point_cloud",
                    "--hardware-keepout-json", str(point_cloud),
                    "--hardware-keepout-agreement-file", str(path),
                ]
            )
            with mock.patch.object(
                schema, "EXPORT_AGREEMENTS", type(schema.EXPORT_AGREEMENTS)({key: agreement})
            ):
                with self.assertRaisesRegex(ValueError, "both"):
                    keepout.keepout_config_from_args(args, stage="single_stage", device=_spec())

    def test_vessel_clearance_flag_range(self):
        for value in ("0", "-1", "1e7", "nan"):
            with self.subTest(value=value):
                args = self._parser("single_stage").parse_args(
                    ["--vessel-keepout-clearance", value]
                )
                with self.assertRaises(ValueError):
                    keepout.keepout_config_from_args(args, stage="single_stage", device=_spec())


class TestGlbLoaderBinding(unittest.TestCase):
    def test_point_cloud_stale_glb_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glb = tmp / "geometry.glb"
            glb.write_bytes(b"live glb")
            path = _point_cloud(tmp)
            with self.assertRaisesRegex(ValueError, "does not match"):
                keepout.load_keepout(
                    _config(path, glb_path=glb), device=_spec()
                )

    def test_sdf_stale_glb_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glb = tmp / "geometry.glb"
            glb.write_bytes(b"live glb")
            manifest = _sdf_export(tmp)
            with self.assertRaisesRegex(ValueError, "does not match"):
                keepout.load_keepout(
                    _config(manifest, backend="sdf", glb_path=glb), device=_spec()
                )

    def test_matching_glb_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            glb = tmp / "geometry.glb"
            glb.write_bytes(b"live glb")
            path = _point_cloud(tmp)
            content = json.loads(path.read_text(encoding="utf-8"))
            content["provenance"]["glb_sha256"] = schema.sha256_file(glb)
            path.write_text(json.dumps(content), encoding="utf-8")
            loaded = keepout.load_keepout(_config(path, glb_path=glb), device=_spec())
            self.assertTrue(loaded.glb.verified)
            self.assertEqual(loaded.glb.sha256, schema.sha256_file(glb))


class TestSyntheticWriterDetails(unittest.TestCase):
    def test_point_cloud_writer_sorts_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = schema.write_synthetic_point_cloud_export(
                tmp,
                groups={
                    "zeta": np.array([[3.0, 0.0, 0.4]]),
                    "alpha": np.array([[3.0, 0.3, 0.1], [3.1, 0.2, 0.1]]),
                },
                recorded_min_distance_m=CORNER_REACH + 0.1,
            )
            content = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([group["label"] for group in content["groups"]], ["alpha", "zeta"])
            loaded = keepout.load_keepout(_config(path), device=_spec())
            self.assertEqual(loaded.groups, ("alpha", "zeta"))
            self.assertEqual(loaded.data.group_index.ends, (2, 3))
            self.assertEqual(loaded.data.point_weight, 1.0)

    def test_point_cloud_writer_rejects_bad_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cases = [
                np.zeros(3),
                np.zeros((0, 3)),
                np.zeros((2, 4)),
                np.array([[True, False, True]]),
                np.array([[1.0 + 0.0j, 0.0, 0.0]]),
                np.array([["1", "2", "3"]]),
                np.array([[np.nan, 0.0, 0.0]]),
            ]
            for index, points in enumerate(cases):
                with self.subTest(index=index):
                    with self.assertRaisesRegex(ValueError, "groups"):
                        schema.write_synthetic_point_cloud_export(
                            tmp, groups={"g": points}, recorded_min_distance_m=1.0
                        )

    def test_sdf_writer_rejects_bad_shapes_and_margins(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for factory in (
                lambda: schema.SyntheticSdfShape("sphere", (0.0, 0.0, 0.0), (0.2, 0.2, 0.3)),
                lambda: schema.SyntheticSdfShape("box", (0.0, 0.0, 0.0), (0.2, 0.2, -0.1)),
            ):
                with self.subTest(factory=factory):
                    with self.assertRaises(ValueError):
                        factory()
            for kwargs in (
                dict(safety_margin_m=0.0, error_budget_m=0.05),
                dict(safety_margin_m=0.1, error_budget_m=0.0),
                dict(safety_margin_m=np.nan, error_budget_m=0.05),
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        schema.write_synthetic_sdf_export(
                            tmp, groups={"g": _sdf_shape()}, **kwargs
                        )
            with self.assertRaisesRegex(ValueError, "kind"):
                schema.SyntheticSdfShape("cone", (0.0, 0.0, 0.0), (0.2, 0.2, 0.2))
            with self.assertRaisesRegex(ValueError, "three"):
                schema.SyntheticSdfShape("sphere", (0.0, 0.0), (0.2, 0.2, 0.2))

    def test_sdf_float32_payload_becomes_float64(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _sdf_export(tmp)
            content = json.loads(manifest.read_text(encoding="utf-8"))
            data_path = tmp / content["data_file"]
            with np.load(data_path, allow_pickle=False) as payload:
                fields = {key: payload[key].astype(np.float32) for key in payload}
            np.savez_compressed(data_path, **fields)
            content["data_sha256"] = schema.sha256_file(data_path)
            manifest.write_text(json.dumps(content), encoding="utf-8")
            loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
            for group in loaded.data.groups:
                self.assertEqual(group.grid.dtype, np.float64)

    def test_sdf_out_of_grid_sentinel_is_the_narrow_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
        group = loaded.data.groups[0]
        value = keepout._sdf_trilinear_numpy(
            group.grid,
            group.origin_m,
            group.spacing_m,
            np.array([[100.0, 100.0, 100.0]]),
            outside_value=group.narrow_band_m,
        )
        self.assertEqual(value[0], group.narrow_band_m)

    def test_sdf_patch_is_loaded_and_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _sdf_export(tmp, shapes={"sphere": _sdf_shape("sphere", (0.0, 0.0, 0.0), (0.5, 0.5, 0.5))})
            content = json.loads(manifest.read_text(encoding="utf-8"))
            data_path = tmp / content["data_file"]
            with np.load(data_path, allow_pickle=False) as payload:
                fields = {key: payload[key] for key in payload}
            patch_grid, patch_origin, patch_spacing = schema._sdf_grid(
                _sdf_shape("sphere", (0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), 0.05
            )
            fields["patch_field"] = patch_grid
            np.savez_compressed(data_path, **fields)
            content["data_sha256"] = schema.sha256_file(data_path)
            content["groups"][0]["patches"] = [
                {
                    "label": "fine",
                    "origin_m": patch_origin.tolist(),
                    "spacing_m": float(patch_spacing),
                    "shape": list(patch_grid.shape),
                    "field_key": "patch_field",
                    "effective_margin_m": content["groups"][0]["effective_margin_m"],
                    "narrow_band_m": content["groups"][0]["narrow_band_m"],
                    "sign_method": "analytic_signed_distance",
                }
            ]
            manifest.write_text(json.dumps(content), encoding="utf-8")
            loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
        group = loaded.data.groups[0]
        self.assertEqual(len(group.patches), 1)
        self.assertEqual(group.patches[0].label, "fine")
        self.assertLess(group.patches[0].spacing_m, group.spacing_m)
        self.assertEqual(group.patches[0].effective_margin_m, group.effective_margin_m)

    def test_sdf_static_coverage_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            content = json.loads(manifest.read_text(encoding="utf-8"))
            content["static_hardware_keys"] = ["sphere", "missing"]
            manifest.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not cover"):
                keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())

    def test_sdf_error_budget_is_cross_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            original = json.loads(manifest.read_text(encoding="utf-8"))
            cases = [
                ("e_total_m", 99.0),
                ("e_sweep_sample_m", 0.0),
                ("effective_margin_m", 0.0),
            ]
            for key, value in cases:
                with self.subTest(key=key):
                    content = json.loads(json.dumps(original))
                    if key == "e_total_m":
                        content["error_budget_m"][key] = value
                    elif key == "e_sweep_sample_m":
                        content["error_budget_m"][key] = value
                        content["error_budget_m"]["e_total_m"] = 0.0
                    else:
                        content[key] = value
                    manifest.write_text(json.dumps(content), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())


class TestGradientShapes(unittest.TestCase):
    def _terms(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp = Path(temporary.name)
        point = _point_cloud(tmp, groups={"shell": np.array([[3.0, 0.0, 0.12]])})
        _, point_term = _loaded_term(point)
        manifest = _sdf_export(tmp, shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.5, 0.5, 0.5))})
        _, sdf_term = _loaded_term(manifest, backend="sdf")
        vessel_term = keepout.build_vessel_band_term(
            [_curve()], half_w=HALF_W, half_d=HALF_D, minimum_clearance_m=0.1,
            winding_r0=lambda: 3.0, vessel_r0=10.0, vessel_minor_radius=5.0,
        )
        return point_term, sdf_term, vessel_term

    def test_dj_is_float64_and_has_the_term_dof_count(self):
        for term in self._terms():
            with self.subTest(term=type(term).__name__):
                gradient = np.asarray(term.dJ())
                self.assertEqual(gradient.shape, np.asarray(term.x).shape)
                self.assertEqual(gradient.dtype, np.float64)
                self.assertTrue(np.all(np.isfinite(gradient)))

    def test_alm_row_is_finite_at_every_term(self):
        for term in self._terms():
            with self.subTest(term=type(term).__name__):
                row = term.alm_row()
                self.assertEqual(len(row), 4)
                self.assertTrue(np.isfinite(row[0]))
                self.assertTrue(np.all(np.isfinite(row[1])))
                self.assertTrue(np.isfinite(row[2]))
                self.assertTrue(np.isfinite(row[3]))
                self.assertGreaterEqual(row[2], row[3])

    def test_row_values_matches_alm_row_without_gradient(self):
        for term in self._terms():
            with self.subTest(term=type(term).__name__):
                with mock.patch.object(
                    type(term),
                    "_smooth_row_gradient",
                    side_effect=AssertionError("row gradient evaluated"),
                ):
                    smooth, hard = term.row_values()
                smooth_alm, _gradient, hard_alm, dual = term.alm_row()
                self.assertEqual(smooth, smooth_alm)
                self.assertEqual(hard, hard_alm)
                self.assertEqual(hard_alm, dual)


class TestThresholdGradients(unittest.TestCase):
    def test_point_cloud_threshold_finite_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.3]])})
            _, term = _loaded_term(path)
        x0 = np.asarray(term.x).copy()
        direction = np.zeros(x0.size)
        direction[3] = 1.0
        value0 = term.J()
        predicted = float(np.asarray(term.dJ()) @ direction)
        step = 1.0e-6
        term.x = x0 + step * direction
        forward = (term.J() - value0) / step
        term.x = x0 - step * direction
        backward = (value0 - term.J()) / step
        term.x = x0
        self.assertAlmostEqual(0.5 * (forward + backward), predicted, places=5)
        self.assertLess(abs(0.5 * (forward + backward) - predicted), 1.0e-4)

    def test_sdf_threshold_value_is_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(
                Path(tmp),
                shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.4, 0.4, 0.4))},
            )
            loaded, term = _loaded_term(manifest, backend="sdf")
        minimum = term.per_group_proxy_min_clearance_m()["sphere"]
        margin = loaded.group_margins_m["sphere"]
        self.assertAlmostEqual(minimum, -0.4, places=6)
        row = term.alm_row()
        self.assertAlmostEqual(row[3], (margin - minimum) / margin, places=12)
        self.assertAlmostEqual(row[2], (margin - minimum) / margin, places=12)
        self.assertTrue(np.isfinite(row[0]))


class TestMultiGroupShortestDistance(unittest.TestCase):
    def test_sdf_dual_uses_each_group_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # The large group has the smaller margin and the worse normalized
            # shortfall, so a single max-margin scale gives a different row.
            manifest = _sdf_export(
                tmp,
                shapes={
                    "small": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.2, 0.2, 0.2)),
                    "large": _sdf_shape("sphere", (3.3, 0.0, 0.1), (0.8, 0.8, 0.8)),
                },
            )
            sha = schema.sha256_file(manifest)
            agreement = schema.ExportAgreement(
                export="multi",
                kind="sdf",
                default_required_clearance_m=0.2,
                in_loop_minus_cad_m={"small": 0.01, "large": -0.5},
                measured_at="audit",
            )
            loaded = keepout.load_keepout(
                _config(manifest, backend="sdf", required_clearance_m=0.2),
                device=_spec(),
                agreements={sha: agreement},
            )
            term = keepout.build_keepout_term(
                loaded, [_curve()], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            )
        per_group = term.per_group_proxy_min_clearance_m()
        margins = loaded.group_margins_m
        self.assertAlmostEqual(margins["small"], 0.21, places=12)
        self.assertEqual(margins["large"], 0.2)
        expected = max(
            (margins[label] - per_group[label]) / margins[label] for label in per_group
        )
        stale = max(
            (margins[label] - per_group[label]) / max(margins.values())
            for label in per_group
        )
        row = term.alm_row()
        self.assertEqual(row[3], expected)
        self.assertEqual(row[2], expected)
        self.assertNotEqual(expected, stale)
        self.assertEqual(term.proxy_min_clearance_m(), min(per_group.values()))
        self.assertNotEqual(per_group["small"], per_group["large"])

    def test_point_cloud_group_order_matches_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(
                Path(tmp),
                groups={
                    "b": np.array([[3.0, 0.0, 0.12]]),
                    "a": np.array([[3.0, 0.3, 0.1]]),
                },
            )
            loaded, term = _loaded_term(path)
        self.assertEqual(loaded.groups, ("a", "b"))
        self.assertEqual(tuple(term.per_group_proxy_min_clearance_m()), ("a", "b"))

    def test_large_cloud_is_scanned_in_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(7)
            points = rng.normal(size=(5000, 3)) * 0.1 + np.array([3.0, 0.0, 0.1])
            path = _point_cloud(Path(tmp), groups={"many": points})
            loaded, term = _loaded_term(path)
        per_group = term.per_group_proxy_min_clearance_m()
        self.assertTrue(np.isfinite(per_group["many"]))
        self.assertTrue(np.isfinite(term.J()))
        self.assertTrue(np.all(np.isfinite(term.dJ())))


class TestInfeasibleGeometry(unittest.TestCase):
    def test_point_inside_channel_scores_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.1]])})
            _, term = _loaded_term(path)
        row = term.alm_row()
        self.assertGreater(row[2], 0.0)
        self.assertTrue(np.isfinite(row[0]))
        self.assertTrue(np.all(np.isfinite(row[1])))

    def test_nonfinite_cloud_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            content = json.loads(path.read_text(encoding="utf-8"))
            content["groups"][0]["points"][0][0] = float("inf")
            path.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite"):
                keepout.load_keepout(_config(path), device=_spec())

    def test_nonfinite_sdf_grid_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _sdf_export(tmp)
            content = json.loads(manifest.read_text(encoding="utf-8"))
            data_path = tmp / content["data_file"]
            with np.load(data_path, allow_pickle=False) as payload:
                fields = {key: payload[key] for key in payload}
            fields["field_0"][0, 0, 0] = np.inf
            np.savez_compressed(data_path, **fields)
            content["data_sha256"] = schema.sha256_file(data_path)
            manifest.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite"):
                keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())

    def test_nonfinite_winding_radius_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp), groups={"shell": np.array([[3.0, 0.0, 0.12]])})
            loaded = keepout.load_keepout(_config(path), device=_spec())
        before = np.asarray(_curve().x).copy()
        with self.assertRaisesRegex(ValueError, "winding_r0"):
            keepout.build_keepout_term(
                loaded, [_curve()], half_w=HALF_W, half_d=HALF_D,
                winding_r0=lambda: np.nan,
            )
        np.testing.assert_array_equal(np.asarray(_curve().x), before)

    def test_load_requires_a_device_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            with self.assertRaisesRegex(ValueError, "device"):
                keepout.load_keepout(_config(path), device=None)


class TestSparseLoaderDetails(unittest.TestCase):
    def _load(self, manifest):
        loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
        return loaded.data.groups[0]

    def test_interior_fill_count_is_exposed(self):
        stored = [(1, 2, 2), (3, 2, 2), (2, 1, 2), (2, 3, 2), (2, 2, 1), (2, 2, 3), (0, 2, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, [-0.1] * len(stored))
            group = self._load(manifest)
        self.assertEqual(group.interior_fill_cell_count, 1)
        self.assertEqual(group.grid[2, 2, 2], -group.narrow_band_m)

    def test_inside_out_body_is_refused(self):
        stored = [(1, 2, 2), (3, 2, 2), (2, 1, 2), (2, 3, 2), (2, 2, 1), (2, 2, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, [-0.1] * len(stored))
            with self.assertRaisesRegex(ValueError, "inside-out"):
                self._load(manifest)

    def test_duplicate_sparse_indices_are_refused(self):
        stored = [(2, 2, 2), (2, 2, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, [-0.1, -0.1])
            with self.assertRaisesRegex(ValueError, "duplicates"):
                self._load(manifest)

    def test_out_of_shape_indices_are_refused(self):
        stored = [(9, 2, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, [-0.1])
            with self.assertRaisesRegex(ValueError, "exceed"):
                self._load(manifest)

    def test_nonfinite_sparse_values_are_refused(self):
        stored = [(2, 2, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, [np.nan])
            with self.assertRaisesRegex(ValueError, "finite"):
                self._load(manifest)

    def test_sparse_interior_and_exterior_values_are_monotone(self):
        stored = [(1, 2, 2), (3, 2, 2), (2, 1, 2), (2, 3, 2), (2, 2, 1), (2, 2, 3), (0, 2, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(Path(tmp), stored, [-0.1] * len(stored))
            group = self._load(manifest)
        self.assertLess(group.grid[2, 2, 2], group.grid[1, 2, 2])
        self.assertLess(group.grid[1, 2, 2], group.grid[4, 4, 4])

    def test_zero_cell_grid_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _write_sparse_sdf(
                Path(tmp), [(0, 0, 0)], [-0.1], shape=(1, 2, 2)
            )
            with self.assertRaisesRegex(ValueError, "dimension"):
                self._load(manifest)


class TestOutOfGridDetails(unittest.TestCase):
    def test_exact_zero_node_is_outside_in_both_paths(self):
        grid = np.array([[[0.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]])
        origin = np.zeros(3)
        points = np.array([[0.0, 0.0, 0.0]])
        numpy_value = keepout._sdf_trilinear_numpy(grid, origin, 1.0, points, 5.0)
        jax_value = np.asarray(
            keepout._sdf_trilinear(jnp.asarray(grid), jnp.asarray(origin), 1.0, jnp.asarray(points), 5.0)
        )
        np.testing.assert_array_equal(numpy_value, jax_value)
        self.assertEqual(numpy_value[0], 0.0)
        self.assertFalse(bool(keepout._sdf_inside(numpy_value)[0]))
        self.assertFalse(bool(np.asarray(keepout._sdf_inside(jax_value))[0]))

    def test_upper_face_is_inside_the_grid(self):
        grid = np.arange(8.0).reshape((2, 2, 2))
        origin = np.array([0.0, 0.0, 0.0])
        upper = np.array([[1.0, 1.0, 1.0]])
        value = keepout._sdf_trilinear_numpy(grid, origin, 1.0, upper, -1.0)
        self.assertEqual(value[0], grid[-1, -1, -1])


class TestSdfDistinctNames(unittest.TestCase):
    def test_two_sdf_terms_follow_dof_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp), shapes={"sphere": _sdf_shape("sphere", (3.0, 0.0, 0.0), (0.5, 0.5, 0.5))})
            loaded = keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())
        curves = [_curve()]
        first = keepout.build_keepout_term(
            loaded, curves, half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
        )
        second = keepout.build_keepout_term(
            loaded, curves, half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
        )
        self.assertNotEqual(first.name, second.name)
        value = first.J()
        self.assertEqual(second.J(), value)
        moved = np.array(CURVE_DOFS, dtype=np.float64)
        moved[2] += 0.01
        curves[0].x = moved
        self.assertEqual(first.J(), second.J())
        self.assertNotEqual(first.J(), value)
        fresh = keepout.build_keepout_term(
            loaded, curves, half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
        )
        self.assertEqual(fresh.J(), first.J())


class TestResultsDetails(unittest.TestCase):
    def test_agreement_backed_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _sdf_export(tmp)
            sha = schema.sha256_file(manifest)
            agreement = schema.ExportAgreement(
                export="results-audit", kind="sdf", default_required_clearance_m=0.2,
                in_loop_minus_cad_m={"sphere": 0.01}, measured_at="audit",
            )
            config = _config(
                manifest, backend="sdf", clearance_policy="measured_correction",
                allow_off_spec=True,
            )
            loaded = keepout.load_keepout(config, device=_spec(), agreements={sha: agreement})
            term = keepout.build_keepout_term(
                loaded, [_curve()], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            )
        fields = keepout.keepout_results_fields(loaded, term)
        self.assertEqual(fields["HARDWARE_SDF_CLEARANCE_POLICY"], "measured_correction")
        self.assertEqual(fields["HARDWARE_SDF_EVIDENCE_STATUS"], "EMPIRICAL_REQUIRES_CANDIDATE_CHECK")
        self.assertEqual(fields["HARDWARE_KEEPOUT_REQUIRED_CLEARANCE_M"], 0.2)
        self.assertEqual(fields["HARDWARE_KEEPOUT_EXPORT_SHA256"], sha)
        self.assertIsNone(fields["HARDWARE_KEEPOUT_GLB_SHA256"])
        json.dumps(fields)

    def test_results_with_loaded_but_no_term(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            loaded = keepout.load_keepout(_config(path), device=_spec())
        fields = keepout.keepout_results_fields(loaded, None)
        self.assertEqual(fields["HARDWARE_KEEPOUT_BACKEND"], "point_cloud")
        self.assertIsNone(fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"])
        self.assertIsNone(fields["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M"])

    def test_proxy_keys_carry_proxy_wording(self):
        keys = {
            "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M",
            "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M",
        }
        for key in keys:
            with self.subTest(key=key):
                self.assertIn("PROXY", key)
                self.assertTrue(key.endswith("_M"))


class TestValidInputExtras(unittest.TestCase):
    def setUp(self):
        self.curve = _curve()
        self.before = np.asarray(self.curve.x, dtype=np.float64).copy()

    def _assert_invalid(self, parameter, call):
        with self.assertRaisesRegex(ValueError, parameter):
            call()
        np.testing.assert_array_equal(np.asarray(self.curve.x), self.before)

    def test_object_and_bool_arrays_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for points in (
                np.array([[object(), 0.0, 0.0]], dtype=object),
                np.array([[True, False, True]], dtype=bool),
                np.array([[1.0j, 0.0, 0.0]], dtype=complex),
            ):
                with self.subTest(dtype=points.dtype):
                    self._assert_invalid(
                        "groups",
                        lambda points=points: schema.write_synthetic_point_cloud_export(
                            tmp, groups={"g": points}, recorded_min_distance_m=1.0
                        ),
                    )
            self._assert_invalid(
                r"size_m\[0\]",
                lambda: schema.SyntheticSdfShape("sphere", (0.0, 0.0, 0.0), (True, 0.2, 0.2)),
            )

    def test_float32_inputs_are_promoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = schema.write_synthetic_point_cloud_export(
                tmp,
                groups={"g": np.array([[3.0, 0.0, 0.3]], dtype=np.float32)},
                recorded_min_distance_m=np.float32(CORNER_REACH + 0.1),
            )
            loaded = keepout.load_keepout(_config(path), device=_spec())
            self.assertEqual(loaded.data.points.dtype, np.float64)
            self.assertAlmostEqual(next(iter(loaded.group_margins_m.values())), 0.1, places=6)

    def test_duplicate_and_empty_point_cloud_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            content = json.loads(path.read_text(encoding="utf-8"))
            content["groups"] = [content["groups"][0], content["groups"][0]]
            path.write_text(json.dumps(content), encoding="utf-8")
            self._assert_invalid(
                "duplicate",
                lambda: keepout.load_keepout(_config(path), device=_spec()),
            )
            content = json.loads(_point_cloud(Path(tmp)).read_text(encoding="utf-8"))
            content["groups"][0]["points"] = []
            path.write_text(json.dumps(content), encoding="utf-8")
            self._assert_invalid(
                "shape",
                lambda: keepout.load_keepout(_config(path), device=_spec()),
            )

    def test_duplicate_sdf_group_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            content = json.loads(manifest.read_text(encoding="utf-8"))
            content["groups"] = [content["groups"][0], content["groups"][0]]
            manifest.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())

    def test_required_flag_names_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            with self.assertRaisesRegex(ValueError, r"weight.*-1\.0"):
                keepout.KeepoutConfig(
                    "point_cloud", path, None, "validated", None, -1.0, 1.0,
                    SAFETY_M, False, {},
                )
            with self.assertRaisesRegex(ValueError, r"vessel_clearance_m.*0\.0"):
                keepout.KeepoutConfig(
                    "point_cloud", path, None, "validated", None, 1.0, 1.0,
                    0.0, False, {},
                )

    def test_sha_digests_must_be_lowercase(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _sdf_export(Path(tmp))
            content = json.loads(manifest.read_text(encoding="utf-8"))
            content["data_sha256"] = content["data_sha256"].upper()
            manifest.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "64 lowercase"):
                keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())

    def test_directories_are_not_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(ValueError, "regular file"):
                schema.sha256_file(directory)
            with self.assertRaisesRegex(ValueError, "regular file"):
                schema.load_agreement_file(directory)
            with self.assertRaisesRegex(ValueError, "regular file"):
                schema.verify_glb_binding("a" * 64, directory)

    def test_geometry_and_loaded_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _point_cloud(Path(tmp))
            loaded = keepout.load_keepout(_config(path), device=_spec())
        self._assert_invalid(
            "loaded",
            lambda: keepout.build_keepout_term(
                None, [self.curve], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            ),
        )
        self._assert_invalid(
            "curves",
            lambda: keepout.build_vessel_band_term(
                [], half_w=HALF_W, half_d=HALF_D, minimum_clearance_m=0.1,
                winding_r0=lambda: 3.0, vessel_r0=10.0, vessel_minor_radius=5.0,
            ),
        )
        self._assert_invalid(
            "minimum_clearance",
            lambda: keepout.build_vessel_band_term(
                [self.curve], half_w=HALF_W, half_d=HALF_D, minimum_clearance_m=0.0,
                winding_r0=lambda: 3.0, vessel_r0=10.0, vessel_minor_radius=5.0,
            ),
        )
        self._assert_invalid(
            "vessel_minor_radius",
            lambda: keepout.build_vessel_band_term(
                [self.curve], half_w=HALF_W, half_d=HALF_D, minimum_clearance_m=0.1,
                winding_r0=lambda: 3.0, vessel_r0=10.0, vessel_minor_radius=0.0,
            ),
        )
        self.assertEqual(loaded.backend, "point_cloud")

    def test_sampled_count_helper_validates_scales(self):
        for arguments in (
            (0.0, HALF_W, HALF_D, 0.1),
            (0.1, 0.0, HALF_D, 0.1),
            (0.1, HALF_W, 0.0, 0.1),
            (0.1, HALF_W, HALF_D, np.nan),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    keepout._swept_surface_sample_counts(*arguments)

    def test_npz_object_arrays_are_never_unpickled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = _sdf_export(tmp)
            content = json.loads(manifest.read_text(encoding="utf-8"))
            data_path = tmp / content["data_file"]
            np.savez(data_path, field_0=np.array([object()], dtype=object))
            content["data_sha256"] = schema.sha256_file(data_path)
            manifest.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(ValueError):
                keepout.load_keepout(_config(manifest, backend="sdf"), device=_spec())

    def test_sdf_screened_scan_matches_unscreened_including_positive_and_clear_cells(self):
        """Exact parity vs unscreened scan on positive-margin, clear-slack, and patched grids."""
        # Test three constant-grid values against a 2 mm margin / 4 mm threshold:
        # 0.3 mm (positive yet violated), 8 mm (clear beyond threshold), 12 mm (farther clear).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            device = _spec(
                hardware_keepout_safety_margin_m=0.002,
                channel_width_binormal_m=0.04,
                channel_depth_normal_m=0.04,
            )
            curve = CurveXYZFourier(16, 1)
            curve.set("xc(0)", 3.0)
            curve.set("xc(1)", 0.25)
            curve.set("zs(1)", 0.25)
            for label, fill_val, expected_shortfall in (
                ("pos_violated", 0.0003, (0.002 - 0.0003) / 0.002),
                ("clear_8mm", 0.008, (0.002 - 0.008) / 0.002),
                ("clear_12mm", 0.012, (0.002 - 0.012) / 0.002),
            ):
                with self.subTest(case=label):
                    sub = root / label
                    sub.mkdir()
                    grid = np.full((12, 12, 12), fill_val, dtype=np.float64)
                    data_path = sub / "hardware_sdf.npz"
                    np.savez(data_path, g=grid)
                    manifest = {
                        "schema_version": 1,
                        "kind": "hardware_sdf",
                        "frame": "machine_metres_zup",
                        "units": "m",
                        "data_file": "hardware_sdf.npz",
                        "data_sha256": schema.sha256_file(data_path),
                        "safety_margin_m": 0.001,
                        "effective_margin_m": 0.002,
                        "narrow_band_m": 0.035,
                        "error_budget_m": {
                            "e_sweep_sample_m": 0.001,
                            "e_grid_m": 0.0,
                            "e_sign_m": 0.0,
                            "e_mesh_m": 0.0,
                            "e_oracle_mapping_m": 0.0,
                            "e_total_m": 0.001,
                        },
                        "static_hardware_keys": ["g"],
                        "groups": [
                            {
                                "label": "g",
                                "field_key": "g",
                                "origin_m": [2.5, -0.5, -0.5],
                                "spacing_m": 0.1,
                                "shape": [12, 12, 12],
                                "sign_method": "analytic_signed_distance",
                            }
                        ],
                    }
                    manifest_path = sub / "hardware_sdf.json"
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                    loaded = keepout.load_keepout(
                        _config(manifest_path, backend="sdf"), device=device
                    )
                    term = keepout.build_keepout_term(
                        loaded,
                        [curve],
                        half_w=0.02,
                        half_d=0.02,
                        winding_r0=lambda: 3.0,
                    )
                    fast_min = term.per_group_proxy_min_clearance_m()["g"]
                    samples = [term._station_samples(i) for i in range(len(term.curves))]
                    unscreened = keepout._sdf_group_min_distances(
                        term.curves,
                        term.live_winding_r0(),
                        [t["numpy_fields"] for t in term.group_fields],
                        [t["band"] for t in term.group_fields],
                        term.half_w,
                        term.half_d,
                        samples,
                    )
                    self.assertEqual(fast_min, float(unscreened[0]))
                    self.assertAlmostEqual(fast_min, fill_val, places=12)
                    with mock.patch.object(
                        term,
                        "_smooth_row_value",
                        side_effect=AssertionError("hard_row_value must not invoke smooth row"),
                    ):
                        hard = term.hard_row_value()
                    self.assertAlmostEqual(hard, expected_shortfall, places=12)
                    self.assertEqual(hard, term.row_values()[1])

    def test_per_group_clearance_cache_and_invalidation(self):
        """Cached per-group scans reuse one pass per state and invalidate on DOF or patch."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pc_path = _point_cloud(root)
            sdf_path = _sdf_export(root)
            loaded_pc = keepout.load_keepout(_config(pc_path), device=_spec())
            loaded_sdf = keepout.load_keepout(_config(sdf_path, backend="sdf"), device=_spec())
            pc_term = keepout.build_keepout_term(
                loaded_pc, [self.curve], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            )
            sdf_term = keepout.build_keepout_term(
                loaded_sdf, [self.curve], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            )
            vessel_term = keepout.build_vessel_band_term(
                [self.curve],
                half_w=HALF_W,
                half_d=HALF_D,
                minimum_clearance_m=0.05,
                winding_r0=lambda: 3.0,
                vessel_r0=3.0,
                vessel_minor_radius=0.5,
            )
            for label, term, fn_name in (
                ("point_cloud", pc_term, "_point_cloud_shortest_distances"),
                ("sdf", sdf_term, "_sdf_group_min_distances"),
                ("vessel", vessel_term, "_vessel_group_min_distances"),
            ):
                with self.subTest(kind=label):
                    orig = getattr(keepout, fn_name)
                    calls = [0]

                    def counted(*args, _orig=orig, _calls=calls, **kwargs):
                        _calls[0] += 1
                        return _orig(*args, **kwargs)

                    with mock.patch.object(keepout, fn_name, side_effect=counted):
                        h1 = term.hard_row_value()
                        d1 = term.per_group_proxy_min_clearance_m()
                        p1 = term.proxy_min_clearance_m()
                        r1 = term.row_values()
                        a1 = term.alm_row()
                        self.assertEqual(calls[0], 1)
                        self.assertEqual(h1, r1[1])
                        self.assertEqual(h1, a1[2])
                        self.assertEqual(p1, min(d1.values()))
                        # Mutating a curve DOF must invalidate the cache.
                        x0 = self.curve.x.copy()
                        try:
                            self.curve.x = x0 + 1.0e-3
                            _ = term.per_group_proxy_min_clearance_m()
                            self.assertEqual(calls[0], 2)
                        finally:
                            self.curve.x = x0

    def test_sdf_station_frame_and_overlap_match_canonical_jax_frame_bit_exact(self):
        """Station frames and sweep-overlap blends must match canonical JAX _bracket_frame bit-for-bit."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdf_path = _sdf_export(root, error=0.009)
            loaded = keepout.load_keepout(_config(sdf_path, backend="sdf"), device=_spec())
            curve = CurveXYZFourier(64, 2)
            curve.set("xc(0)", 3.013)
            curve.set("xc(1)", 0.241)
            curve.set("yc(1)", 0.037)
            curve.set("ys(1)", -0.053)
            curve.set("zs(1)", 0.257)
            curve.set("xc(2)", -0.019)
            curve.set("zs(2)", 0.011)
            term = keepout.build_keepout_term(
                loaded, [curve], half_w=HALF_W, half_d=HALF_D, winding_r0=lambda: 3.0
            )
            gamma = np.asarray(curve.gamma(), dtype=np.float64)
            jax_frame = tuple(
                np.asarray(part, dtype=np.float64)
                for part in keepout._bracket_frame(jnp.asarray(gamma, dtype=np.float64), 3.0)
            )
            term._station_samples(0)
            for actual, expected in zip(term._frames[0], jax_frame):
                self.assertTrue(np.array_equal(actual, expected))
            counts = keepout._swept_surface_sample_counts(
                term.covering_radius_m, term.half_w, term.half_d, jax_frame[3].max()
            )
            expected_overlap = keepout._sdf_sweep_overlap(
                counts, jax_frame, term.covering_radius_m
            )
            self.assertGreater(expected_overlap.weight, 0.0)
            self.assertIsNotNone(expected_overlap.gradient)
            self.assertTrue(np.any(expected_overlap.gradient != 0.0))
            self.assertEqual(term._overlaps[0].weight, expected_overlap.weight)
            self.assertTrue(
                np.array_equal(term._overlaps[0].gradient, expected_overlap.gradient)
            )

    def test_sdf_fastpath_exact_for_near_band_fill_and_grid_values(self):
        """Near-band fill or grid values within 1e-15 of band must match unpruned brute force bit-exact."""
        band = 0.035
        margin = 0.020
        curve = CurveXYZFourier(16, 1)
        curve.set("xc(0)", 1.0)
        curve.set("xc(1)", 0.2)
        curve.set("zs(1)", 0.2)
        cases = (
            ("fill_below_band", band - 5.0e-16, band - 5.0e-16, -1),
            ("grid_above_band", band + 5.0e-16, None, 1),
            ("exact_band_fill", band, band, 0),
        )
        for case_name, grid_val, fill_value, rel_sign in cases:
            with self.subTest(case=case_name):
                grid = np.full((10, 10, 10), grid_val, dtype=np.float64)
                group = keepout._HardwareSdfGroup(
                    label="g",
                    grid=grid,
                    origin_m=np.array([0.5, -0.5, -0.5], dtype=np.float64),
                    spacing_m=0.1,
                    narrow_band_m=band,
                    effective_margin_m=margin,
                    sign_method="analytic_signed_distance",
                    fill_value_m=fill_value,
                )
                sdf_data = keepout._HardwareSdfData(
                    manifest_sha256="0" * 64,
                    data_sha256="0" * 64,
                    groups=(group,),
                    safety_margin_m=0.5 * margin,
                    error_budget_m={
                        "e_sweep_sample_m": 0.01,
                        "e_grid_m": 0.0,
                        "e_sign_m": 0.0,
                        "e_mesh_m": 0.0,
                        "e_oracle_mapping_m": 0.0,
                        "e_total_m": 0.0,
                    },
                    documented_gate_only={},
                    covered_by_other_in_loop={},
                )
                term = keepout.CurveHardwareSdfKeepout(
                    [curve], sdf_data, half_w=0.02, half_d=0.02, winding_r0=1.0
                )
                fast = term.per_group_proxy_min_clearance_m()["g"]
                gamma = np.asarray(curve.gamma(), dtype=np.float64)
                frame = keepout._bracket_frame_arrays(gamma, term.live_winding_r0())
                coeffs, _ = term._station_samples(0)
                stations = np.arange(len(gamma), dtype=np.intp)
                pts = keepout._swept_station_points_numpy(
                    gamma, frame, stations, np.asarray(coeffs, dtype=np.float64), 0.02, 0.02
                ).reshape((-1, 3))
                brute = float(
                    np.min(
                        keepout._sdf_gridset_trilinear_numpy(
                            term.group_fields[0]["numpy_fields"], pts, outside_value=band
                        )
                    )
                )
                self.assertEqual(fast, brute)
                if rel_sign < 0:
                    self.assertLess(fast, band)
                elif rel_sign > 0:
                    self.assertGreater(fast, band)
                else:
                    self.assertEqual(fast, band)

        # Constant grids filled with non-dyadic narrow bands (where c*(1-t)+c*t
        # rounds 1 ULP below c) must also match the unpruned brute-force oracle bit-exact.
        for non_dyadic_band in (0.01, 0.02, 0.17):
            with self.subTest(case="non_dyadic_exact_band", band=non_dyadic_band):
                nd_margin = 0.6 * non_dyadic_band
                nd_grid = np.full((10, 10, 10), non_dyadic_band, dtype=np.float64)
                nd_group = keepout._HardwareSdfGroup(
                    label="g",
                    grid=nd_grid,
                    origin_m=np.array([0.5, -0.5, -0.5], dtype=np.float64),
                    spacing_m=0.1,
                    narrow_band_m=non_dyadic_band,
                    effective_margin_m=nd_margin,
                    sign_method="analytic_signed_distance",
                    fill_value_m=non_dyadic_band,
                )
                nd_data = keepout._HardwareSdfData(
                    manifest_sha256="0" * 64,
                    data_sha256="0" * 64,
                    groups=(nd_group,),
                    safety_margin_m=0.5 * nd_margin,
                    error_budget_m={
                        "e_sweep_sample_m": 0.01,
                        "e_grid_m": 0.0,
                        "e_sign_m": 0.0,
                        "e_mesh_m": 0.0,
                        "e_oracle_mapping_m": 0.0,
                        "e_total_m": 0.0,
                    },
                    documented_gate_only={},
                    covered_by_other_in_loop={},
                )
                nd_term = keepout.CurveHardwareSdfKeepout(
                    [curve], nd_data, half_w=0.02, half_d=0.02, winding_r0=1.0
                )
                nd_fast = nd_term.per_group_proxy_min_clearance_m()["g"]
                gamma = np.asarray(curve.gamma(), dtype=np.float64)
                frame = keepout._bracket_frame_arrays(gamma, nd_term.live_winding_r0())
                coeffs, _ = nd_term._station_samples(0)
                stations = np.arange(len(gamma), dtype=np.intp)
                pts = keepout._swept_station_points_numpy(
                    gamma, frame, stations, np.asarray(coeffs, dtype=np.float64), 0.02, 0.02
                ).reshape((-1, 3))
                nd_brute = float(
                    np.min(
                        keepout._sdf_gridset_trilinear_numpy(
                            nd_term.group_fields[0]["numpy_fields"],
                            pts,
                            outside_value=non_dyadic_band,
                        )
                    )
                )
                self.assertEqual(nd_fast, nd_brute)
                self.assertLess(nd_brute, non_dyadic_band)

    def test_station_gridset_lower_bounds_extreme_aabb_sound_without_warnings(self):
        """Extreme >= 2**63 or infinite AABB coordinates must clip before intp cast with zero warnings."""
        grid = np.full((12, 12, 12), 0.04, dtype=np.float64)
        grid[10, 5, 5] = -0.01  # minimum sits in block 1 along x (stride 8)
        block = keepout._build_sdf_block_min_grid(grid)
        origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        block_fields = ((block, grid.shape, origin, 0.1),)
        fine_origin = np.array([1.0 - 9.0e-6, 0.0, 0.0], dtype=np.float64)
        fine_block_fields = ((block, grid.shape, fine_origin, 1.0e-6),)
        cases = (
            (
                "hi_overflow_b0",
                block_fields,
                np.array([[1.0e19, 0.5, 0.5]], dtype=np.float64),
                np.array([[1.0e19, 0.1, 0.1]], dtype=np.float64),
                -0.01,
            ),
            (
                "hi_overflow_b1_empty_slice_guard",
                fine_block_fields,
                np.array([[1.0e14, 5.0e-6, 5.0e-6]], dtype=np.float64),
                np.array([[1.0e14 - 1.0, 1.0e-6, 1.0e-6]], dtype=np.float64),
                -0.01,
            ),
            (
                "lo_negative_overflow_covers_all",
                block_fields,
                np.array([[-1.0e19, 0.5, 0.5]], dtype=np.float64),
                np.array([[1.0e19 + 2048.0, 0.1, 0.1]], dtype=np.float64),
                -0.01,
            ),
            (
                "lo_negative_overflow_block0_only",
                block_fields,
                np.array([[-1.0e19, 0.5, 0.5]], dtype=np.float64),
                np.array([[1.0e19, 0.1, 0.1]], dtype=np.float64),
                0.04,
            ),
            (
                "infinite_extents",
                block_fields,
                np.array([[0.5, 0.5, 0.5]], dtype=np.float64),
                np.array([[np.inf, 0.1, 0.1]], dtype=np.float64),
                -0.01,
            ),
            (
                "normal_block0_only",
                block_fields,
                np.array([[0.2, 0.5, 0.5]], dtype=np.float64),
                np.array([[0.1, 0.1, 0.1]], dtype=np.float64),
                0.04,
            ),
        )
        for name, fields, gamma, half_extents, expected_lb in cases:
            with self.subTest(case=name):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    lb, in_grid = keepout._station_gridset_lower_bounds(
                        gamma, half_extents, fields, band=0.05
                    )
                self.assertEqual(caught, [])
                self.assertTrue(bool(in_grid[0]))
                self.assertEqual(float(lb[0]), expected_lb)


if __name__ == "__main__":
    unittest.main()
