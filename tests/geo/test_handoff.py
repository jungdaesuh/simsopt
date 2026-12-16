"""Resume-packet files, validation, identities and wout convention."""

import copy
import dataclasses
import errno
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import simsoptpp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import constraint_table  # noqa: E402
import handoff  # noqa: E402
from simsopt._core.optimizable import load  # noqa: E402
from simsopt.configs import get_data  # noqa: E402
from simsopt.field import BiotSavart, Coil, Current  # noqa: E402
from simsopt.geo import SurfaceRZFourier, SurfaceXYZTensorFourier, Volume  # noqa: E402
from simsopt.geo.boozersurface import BoozerSurface  # noqa: E402
from simsopt.geo.curvecwsfourier import CurveCWSFourierCPP  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402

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


def _curve(R, phi, quad=16):
    curve = CurveXYZFourier(quad, 1)
    c, s = math.cos(phi), math.sin(phi)
    curve.x = np.array(
        [R * c, 0.0, -R * s, R * s, 0.0, R * c, 0.0, R, 0.0]
    )
    return curve


def _surface():
    phis = np.linspace(0.0, 1.0, 8, endpoint=False)
    thetas = np.linspace(0.0, 1.0, 8, endpoint=False)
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
    return surface


def _base_objects():
    tf = Coil(_curve(4.0, 0.0), Current(1.0))
    banana = Coil(_curve(3.2, math.pi / 2.0), Current(0.1))
    field = BiotSavart([tf, banana])
    surface = _surface()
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
        raise RuntimeError("synthetic packet surface did not solve")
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


def _write(directory, device=None):
    field, boozer, result = _base_objects()
    packet = handoff.write_resume_packet(
        directory,
        biot_savart=field,
        boozer_surface=boozer,
        iota=float(result["iota"]),
        G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
        fields=_fields(),
        stem="seed",
        device=_spec() if device is None else device,
    )
    return packet


def _copy_packet(source, destination):
    destination = Path(destination)
    for name in (
        "biot_savart_opt.json",
        "results.json",
        "seed_boozer_surface.json",
        "seed_boozer_state.json",
    ):
        shutil.copy2(source / name, destination / name)
    return (
        destination / "biot_savart_opt.json",
        destination / "seed_boozer_surface.json",
        destination / "results.json",
        destination / "seed_boozer_state.json",
    )


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _refresh_state_sha(results_path, state_path):
    payload = _read(results_path)
    payload["STATE_SHA256"] = _sha(state_path)
    _write_json(results_path, payload)


def _refresh_surface_sha(results_path, surface_path):
    payload = _read(results_path)
    payload["SURFACE_SHA256"] = _sha(surface_path)
    _write_json(results_path, payload)


def _real_spec():
    return _spec(
        tf_current_hard_limit_a=1.0e6,
        banana_current_hard_limit_a=1.0e6,
        coil_length_target_m=4.0,
        coil_length_hard_limit_m=6.0,
        winding_surface_major_radius_m=3.0,
        winding_minor_radius_m=0.6,
    )


def _real_packet(directory):
    """A public NCSX field (oriented to uniform TF current) plus one synthetic CWS banana coil."""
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
    banana_curve = CurveCWSFourierCPP(24, 3, winding, G=1, H=0)
    banana_curve.x = np.array(
        [0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    banana = Coil(banana_curve, Current(2.0e5))
    field = BiotSavart(tf_coils + [banana])
    field.fix_all()
    banana_curve.local_unfix_all()
    banana.current.local_unfix_all()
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
            tf=(0, len(tf_coils)), banana=(len(tf_coils), 1)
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
    return packet, field


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._directory.name)
        cls.packet = _write(cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_schema1_round_trip(self):
        loaded = handoff.load_resume_packet(
            self.packet.bs_path,
            self.packet.surface_path,
            allow_off_spec=False,
            device=_spec(),
        )
        self.assertEqual(loaded, self.packet)
        for name in (
            "biot_savart_opt.json",
            "results.json",
            "seed_boozer_surface.json",
            "seed_boozer_state.json",
        ):
            text = (self.directory / name).read_text(encoding="utf-8")
            self.assertNotIn(str(self.directory), text)
        self.assertEqual(loaded.bs_sha256, _sha(loaded.bs_path))
        self.assertEqual(loaded.surface_sha256, _sha(loaded.surface_path))
        self.assertEqual(loaded.state_sha256, _sha(loaded.state_path))
        fields = handoff.resume_packet_results_fields(loaded)
        self.assertEqual(fields["RESUME_PACKET_SCHEMA_VERSION"], 1)
        self.assertNotIn("SOURCE_PATH", fields)
        payload = _read(loaded.results_path)
        self.assertEqual(payload["TOROIDAL_FLUX"], loaded.toroidal_flux_s)
        self.assertNotIn("toroidal_flux_s", payload)
        self.assertEqual(fields["TOROIDAL_FLUX"], loaded.toroidal_flux_s)

    def test_schema0_round_trip_and_privacy(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            bs_path, surface_path, results_path, state_path = _copy_packet(
                self.directory, directory
            )
            payload = _read(results_path)
            legacy_keys = list(handoff._LEGACY_RESULT_KEYS)
            legacy = {}
            for key in legacy_keys:
                if key in ("SOURCE_PATH", "PILOT_METADATA_NOTE"):
                    legacy[key] = "private-source"
                elif key == "SOURCE_SHA256":
                    legacy[key] = hashlib.sha256(b"legacy").hexdigest()
                elif key in payload:
                    legacy[key] = payload[key]
                else:
                    legacy[key] = 0.0
            legacy["TOROIDAL_FLUX"] = 0.25
            self.assertIn("TOROIDAL_FLUX", legacy)
            self.assertEqual(len(legacy), 22)
            _write_json(results_path, legacy)
            _write_json(state_path, {"iota": self.packet.iota, "G": self.packet.G, "I": 0.0})
            loaded = handoff.load_resume_packet(
                bs_path, surface_path, allow_off_spec=False, device=_spec()
            )
            self.assertEqual(loaded.schema_version, 0)
            self.assertEqual(loaded.toroidal_flux_s, 0.25)
            self.assertIsNone(loaded.wout_convention)
            self.assertIsNone(loaded.wout_off_spec)
            self.assertIsNone(loaded.cc_threshold_m)
            returned = dataclasses.asdict(loaded)
            text = repr(returned) + repr(handoff.resume_packet_results_fields(loaded))
            self.assertNotIn("private-source", text)
            self.assertNotIn("SOURCE_PATH", text)
            self.assertNotIn("PILOT_METADATA_NOTE", text)
            extra = dict(legacy)
            extra["EXTRA"] = 1
            _write_json(results_path, extra)
            with self.assertRaises(ValueError):
                handoff.load_resume_packet(
                    bs_path, surface_path, allow_off_spec=False, device=_spec()
                )

    def _mutation(self, mutate):
        context = tempfile.TemporaryDirectory()
        directory = Path(context.name)
        bs_path, surface_path, results_path, state_path = _copy_packet(
            self.directory, directory
        )
        mutate(bs_path, surface_path, results_path, state_path)
        return context, bs_path, surface_path

    def test_every_packet_validation_rule(self):
        def set_result(key, value):
            def mutate(bs_path, surface_path, results_path, state_path):
                payload = _read(results_path)
                payload[key] = value
                _write_json(results_path, payload)

            return mutate

        def set_groups(value):
            return set_result("COIL_GROUPS", value)

        cases = {
            "missing_state_sidecar": lambda b, s, r, t: t.unlink(),
            "state_surface_file": lambda b, s, r, t: (
                _write_json(t, {**_read(t), "surface_file": "other.json"}),
                _refresh_state_sha(r, t),
            ),
            "state_schema_version": lambda b, s, r, t: (
                _write_json(t, {**_read(t), "schema_version": 0}),
                _refresh_state_sha(r, t),
            ),
            "state_iota_nonfinite": lambda b, s, r, t: (
                _write_json(t, {**_read(t), "iota": float("nan")}),
                _refresh_state_sha(r, t),
            ),
            "state_G_nonfinite": lambda b, s, r, t: (
                _write_json(t, {**_read(t), "G": float("nan")}),
                _refresh_state_sha(r, t),
            ),
            "state_I": lambda b, s, r, t: (
                _write_json(t, {**_read(t), "I": 1.0}),
                _refresh_state_sha(r, t),
            ),
            "state_missing_I": lambda b, s, r, t: (
                _write_json(t, {"iota": 0.1, "G": 0.1}),
                _refresh_state_sha(r, t),
            ),
            "BS_SHA256": set_result("BS_SHA256", "0" * 64),
            "SURFACE_SHA256": set_result("SURFACE_SHA256", "0" * 64),
            "STATE_SHA256": set_result("STATE_SHA256", "0" * 64),
            "missing_BS_SHA256": lambda b, s, r, t: (
                _write_json(r, {k: v for k, v in _read(r).items() if k != "BS_SHA256"})
            ),
            "extra_schema1_key": set_result("EXTRA", 1),
            "FLIP_BANANA": set_result("FLIP_BANANA", 0),
            "order_bool": set_result("order", True),
            "order_zero": set_result("order", 0),
            "tf_current": set_result("TF_CURRENT_A", 2000.0),
            "banana_current": set_result("banana_init_current_A", 2000.0),
            "major_radius": set_result("MAJOR_RADIUS", 0.0),
            "toroidal_flux": set_result("TOROIDAL_FLUX", 1.5),
            "toroidal_flux_negative": set_result("TOROIDAL_FLUX", -0.1),
            "winding_major": set_result("COIL_WINDING_SURFACE_MAJOR_RADIUS_M", 0.0),
            "winding_minor": set_result("COIL_WINDING_SURFACE_MINOR_RADIUS_M", 0.0),
            "winding_r0": set_result("COIL_WINDING_SURFACE_R0_COEFFICIENT_M", 0.0),
            "cc_threshold": set_result("CC_THRESHOLD", 0.0),
            "curvature_threshold": set_result("CURVATURE_THRESHOLD", 0.0),
            "finite_current_mode": set_result("FINITE_CURRENT_MODE", "finite"),
            "boozer_convention": set_result("BOOZER_CURRENT_CONVENTION", "other"),
            "num_proxy": set_result("NUM_PROXY_COILS", 1),
            "num_vf": set_result("NUM_VF_COILS", 1),
            "proxy_current": set_result("PROXY_PLASMA_CURRENT_A", 1.0),
            "vf_current": set_result("VF_CURRENT_A", 1.0),
            "num_tf": set_result("NUM_TF_COILS", 2),
            "num_banana": set_result("NUM_BANANA_COILS", 2),
            "groups_not_contiguous": set_groups(
                [{"role": "tf", "start": 0, "count": 1}, {"role": "banana", "start": 2, "count": 1}]
            ),
            "groups_gap": set_groups(
                [{"role": "tf", "start": 0, "count": 1}, {"role": "banana", "start": 3, "count": 1}]
            ),
            "groups_unknown_role": set_groups(
                [{"role": "tf", "start": 0, "count": 1}, {"role": "other", "start": 1, "count": 1}]
            ),
            "groups_total": set_groups(
                [{"role": "tf", "start": 0, "count": 1}, {"role": "banana", "start": 1, "count": 2}]
            ),
            "wout_convention": set_result("WOUT_CONVENTION", "other"),
            "wout_inconsistent": lambda b, s, r, t: (
                _write_json(
                    r,
                    {
                        **_read(r),
                        "WOUT_CONVENTION": "signed_cw",
                        "WOUT_OFF_SPEC": False,
                    },
                )
            ),
            "wout_off_spec_without_flag": lambda b, s, r, t: (
                _write_json(
                    r,
                    {
                        **_read(r),
                        "WOUT_CONVENTION": "signed_cw",
                        "WOUT_OFF_SPEC": True,
                    },
                )
            ),
            "surface_I": lambda b, s, r, t: (
                _write_json(s, {**_read(s), "I": 0.0}),
                _refresh_surface_sha(r, s),
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                context, bs_path, surface_path = self._mutation(mutate)
                try:
                    with self.assertRaises(ValueError):
                        handoff.load_resume_packet(
                            bs_path, surface_path, allow_off_spec=False, device=_spec()
                        )
                finally:
                    context.cleanup()

    def test_off_spec_rules(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            bs_path, surface_path, results_path, state_path = _copy_packet(
                self.directory, directory
            )
            off_spec_field = load(str(bs_path))
            off_spec_field.coils[0].current.x = np.array([-1.0])
            off_spec_field.save(str(bs_path))
            payload = _read(results_path)
            payload["BS_SHA256"] = hashlib.sha256(bs_path.read_bytes()).hexdigest()
            payload["TF_CURRENT_A"] = -1.0
            payload["WOUT_CONVENTION"] = "positive_ccw"
            payload["WOUT_OFF_SPEC"] = True
            _write_json(results_path, payload)
            with self.assertRaises(ValueError):
                handoff.load_resume_packet(
                    bs_path, surface_path, allow_off_spec=False, device=_spec()
                )
            loaded = handoff.load_resume_packet(
                bs_path, surface_path, allow_off_spec=True, device=_spec()
            )
            self.assertTrue(loaded.wout_off_spec)
            payload["WOUT_OFF_SPEC"] = False
            _write_json(results_path, payload)
            with self.assertRaises(ValueError):
                handoff.load_resume_packet(
                    bs_path, surface_path, allow_off_spec=True, device=_spec()
                )

    def test_identity_changes_with_physical_parameter(self):
        with tempfile.TemporaryDirectory() as first:
            with tempfile.TemporaryDirectory() as second:
                packet_one = _write(Path(first))
                field, boozer, result = _base_objects()
                fields = _fields()
                fields = dataclasses.replace(fields, toroidal_flux_s=0.75)
                packet_two = handoff.write_resume_packet(
                    second,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=fields,
                    stem="seed",
                    device=_spec(),
                )
                self.assertNotEqual(packet_one.results_sha256, packet_two.results_sha256)
                self.assertNotEqual(packet_one.toroidal_flux_s, packet_two.toroidal_flux_s)

    def test_checkpoint_seed_sidecar(self):
        sidecar = handoff.build_checkpoint_seed_sidecar(
            self.packet, checkpoint_iteration=3, runtime_fields={"ITERATION": 3}
        )
        self.assertEqual(sidecar["ARTIFACT_KIND"], "single_stage_checkpoint_seed")
        self.assertEqual(sidecar["CHECKPOINT_SEED_SCHEMA_VERSION"], 1)
        self.assertEqual(sidecar["CHECKPOINT_ITERATION"], 3)
        self.assertEqual(sidecar["ITERATION"], 3)
        text = json.dumps(sidecar, sort_keys=True)
        self.assertNotIn(str(self.directory), text)
        self.assertNotIn("SOURCE_PATH", text)
        with self.assertRaises(ValueError):
            handoff.build_checkpoint_seed_sidecar(
                self.packet,
                checkpoint_iteration=1,
                runtime_fields={"RESUME_BS_SHA256": "0" * 64},
            )

    def test_atomic_write(self):
        target = Path(self.directory) / "atomic"
        target.mkdir()
        original = os.replace
        calls = {"count": 0}

        def fail_second(source, destination):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("simulated rename failure")
            return original(source, destination)

        field, boozer, result = _base_objects()
        with mock.patch.object(handoff.os, "replace", side_effect=fail_second):
            with self.assertRaises(OSError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=_fields(),
                    stem="seed",
                    device=_spec(),
                )
        for name in (
            "biot_savart_opt.json",
            "results.json",
            "seed_boozer_surface.json",
            "seed_boozer_state.json",
        ):
            self.assertFalse((target / name).exists(), name)

    def test_failed_packet_replacement_preserves_existing_valid_packet(self):
        target = Path(self.directory) / "replace_existing"
        target.mkdir()
        first = _write(target)
        names = (
            "biot_savart_opt.json",
            "results.json",
            "seed_boozer_surface.json",
            "seed_boozer_state.json",
        )
        before_bytes = {name: (target / name).read_bytes() for name in names}
        field, boozer, result = _base_objects()
        updated_fields = dataclasses.replace(_fields(), toroidal_flux_s=0.75)

        # 1. Mid-publish rename failure on second live target restores first target.
        original_replace = os.replace
        publish_calls = {"count": 0}

        def fail_second_live_replace(source, destination):
            if Path(destination).parent == target:
                publish_calls["count"] += 1
                if publish_calls["count"] == 2:
                    raise OSError("simulated rename failure during replacement")
            return original_replace(source, destination)

        with mock.patch.object(handoff.os, "replace", side_effect=fail_second_live_replace):
            with self.assertRaises(OSError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        for name in names:
            self.assertTrue((target / name).is_file(), name)
            self.assertEqual((target / name).read_bytes(), before_bytes[name], name)

        # 2. Validation failure on staged packet leaves all four live files untouched.
        with mock.patch.object(
            handoff, "load_resume_packet", side_effect=ValueError("simulated staged validation failure")
        ):
            with self.assertRaises(ValueError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        for name in names:
            self.assertEqual((target / name).read_bytes(), before_bytes[name], name)

        # 3. KeyboardInterrupt right after first live os.replace restores all 4 files.
        kb_calls = {"count": 0}

        def interrupt_after_first_live_replace(source, destination):
            result_val = original_replace(source, destination)
            if Path(destination).parent == target:
                kb_calls["count"] += 1
                if kb_calls["count"] == 1:
                    raise KeyboardInterrupt("simulated interrupt right after rename 1")
            return result_val

        with mock.patch.object(handoff.os, "replace", side_effect=interrupt_after_first_live_replace):
            with self.assertRaises(KeyboardInterrupt):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        for name in names:
            self.assertEqual((target / name).read_bytes(), before_bytes[name], name)

        # 4. Directory fsync failure after all 4 renames still rolls back to prior valid packet.
        with mock.patch.object(
            handoff, "_fsync_directory", side_effect=OSError("simulated dir fsync failure")
        ):
            with self.assertRaises(OSError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        for name in names:
            self.assertEqual((target / name).read_bytes(), before_bytes[name], name)

        # 5. Persistent PermissionError on second target (forward AND rollback) still
        # restores the first target cleanly so all four prior files stay intact.
        second_target = target / "seed_boozer_surface.json"

        def persistent_perm_error(source, destination):
            if Path(destination) == second_target:
                raise PermissionError("persistent permission error on second target")
            return original_replace(source, destination)

        with mock.patch.object(handoff.os, "replace", side_effect=persistent_perm_error):
            with self.assertRaises(PermissionError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        for name in names:
            self.assertEqual((target / name).read_bytes(), before_bytes[name], name)

        reloaded = handoff.load_resume_packet(
            target / "biot_savart_opt.json",
            target / "seed_boozer_surface.json",
            allow_off_spec=True,
            device=_spec(),
        )
        self.assertEqual(reloaded.results_sha256, first.results_sha256)

        # 6. EIO during rollback inspection (Path.is_file / Path.exists) after a
        # second-target publish failure still restores target 1 cleanly and keeps
        # the original packet reloadable with matching hashes.
        changed_field, changed_boozer, changed_result = _base_objects()
        changed_field.coils[1].current.set_dofs(
            changed_field.coils[1].current.get_dofs() + 0.05
        )
        publish_eio_calls = {"count": 0}
        rollback_started = {"active": False}
        original_is_file = Path.is_file
        original_exists = Path.exists

        def fail_second_publish_for_eio(source, destination):
            if Path(destination).parent == target:
                publish_eio_calls["count"] += 1
                if publish_eio_calls["count"] == 2:
                    rollback_started["active"] = True
                    raise OSError("simulated second-target publish failure")
            return original_replace(source, destination)

        def fail_exists_in_rollback(path_self):
            if rollback_started["active"] and ".resume_packet_staging." in str(path_self):
                raise OSError(errno.EIO, "simulated EIO on backup inspection")
            return original_exists(path_self)

        def fail_is_file_in_rollback(path_self):
            if rollback_started["active"] and path_self.parent == target:
                raise OSError(errno.EIO, "simulated EIO on target inspection")
            return original_is_file(path_self)

        with (
            mock.patch.object(handoff.os, "replace", side_effect=fail_second_publish_for_eio),
            mock.patch.object(Path, "exists", autospec=True, side_effect=fail_exists_in_rollback),
            mock.patch.object(Path, "is_file", autospec=True, side_effect=fail_is_file_in_rollback),
        ):
            with self.assertRaises(OSError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=changed_field,
                    boozer_surface=changed_boozer,
                    iota=float(changed_result["iota"]),
                    G=float(changed_result["G"]) if changed_result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        for name in names:
            self.assertEqual((target / name).read_bytes(), before_bytes[name], name)
        reloaded_after_eio = handoff.load_resume_packet(
            target / "biot_savart_opt.json",
            target / "seed_boozer_surface.json",
            allow_off_spec=True,
            device=_spec(),
        )
        self.assertEqual(reloaded_after_eio.bs_sha256, first.bs_sha256)
        self.assertEqual(reloaded_after_eio.results_sha256, first.results_sha256)

        # 7. When a backup restore itself fails with EIO, staging/backup directory is
        # preserved on disk so recovery data is never destroyed by cleanup.
        first_target = target / "biot_savart_opt.json"
        restore_fail_calls = {"publish": 0}

        def fail_publish_and_restore(source, destination):
            dst = Path(destination)
            if dst.parent == target:
                if ".resume_packet_staging." in str(source) and "backup_" in Path(source).name:
                    if dst == first_target:
                        raise OSError(errno.EIO, "simulated EIO during target-1 restore")
                else:
                    restore_fail_calls["publish"] += 1
                    if restore_fail_calls["publish"] == 2:
                        raise OSError("simulated second-target publish failure")
            return original_replace(source, destination)

        with mock.patch.object(handoff.os, "replace", side_effect=fail_publish_and_restore):
            with self.assertRaises(OSError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=changed_field,
                    boozer_surface=changed_boozer,
                    iota=float(changed_result["iota"]),
                    G=float(changed_result["G"]) if changed_result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        preserved_stages = list(target.glob(".resume_packet_staging.*"))
        self.assertEqual(len(preserved_stages), 1)
        backup_files = list((preserved_stages[0] / "backups").glob("backup_*biot_savart_opt.json"))
        self.assertEqual(len(backup_files), 1)
        self.assertEqual(backup_files[0].read_bytes(), before_bytes["biot_savart_opt.json"])

        # 8. EIO during backup-phase target inspection (Path.stat) must abort
        # BEFORE touching any live file instead of treating the file as absent
        # and unlinking it during rollback (guards Python 3.14 Path.exists).
        stat_target = Path(self.directory) / "replace_stat_eio"
        stat_target.mkdir()
        stat_first = _write(stat_target)
        stat_before = {name: (stat_target / name).read_bytes() for name in names}
        original_stat = Path.stat

        def fail_stat_on_second_target(path_self, *args, **kwargs):
            if path_self == stat_target / "seed_boozer_surface.json":
                raise OSError(errno.EIO, "simulated EIO during backup inspection")
            return original_stat(path_self, *args, **kwargs)

        with mock.patch.object(Path, "stat", autospec=True, side_effect=fail_stat_on_second_target):
            with self.assertRaises(OSError) as ctx:
                handoff.write_resume_packet(
                    stat_target,
                    biot_savart=changed_field,
                    boozer_surface=changed_boozer,
                    iota=float(changed_result["iota"]),
                    G=float(changed_result["G"]) if changed_result["G"] != 0.0 else simsoptpp.MU0,
                    fields=updated_fields,
                    stem="seed",
                    device=_spec(),
                )
        self.assertEqual(ctx.exception.errno, errno.EIO)
        for name in names:
            self.assertTrue((stat_target / name).is_file(), name)
            self.assertEqual((stat_target / name).read_bytes(), stat_before[name], name)
        stat_reloaded = handoff.load_resume_packet(
            stat_target / "biot_savart_opt.json",
            stat_target / "seed_boozer_surface.json",
            allow_off_spec=True,
            device=_spec(),
        )
        self.assertEqual(stat_reloaded.bs_sha256, stat_first.bs_sha256)
        self.assertEqual(stat_reloaded.results_sha256, stat_first.results_sha256)

    def test_solve_packet_surface(self):
        with tempfile.TemporaryDirectory() as name:
            real_packet, real_field = _real_packet(Path(name))
            solution = handoff.solve_packet_surface(
                real_packet.surface_path,
                real_field,
                tf_coils=real_field.coils[: real_packet.coil_groups.tf[1]],
            )
            self.assertTrue(solution.success, solution.reason)
            self.assertIsNotNone(solution.boozer_surface)
            self.assertNotEqual(solution.iota, 0.0)
        field = load(str(self.packet.bs_path))
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            shutil.copy2(self.packet.surface_path, directory / "lonely_boozer_surface.json")
            missing = handoff.solve_packet_surface(
                directory / "lonely_boozer_surface.json",
                field,
                tf_coils=[field.coils[0]],
            )
            self.assertFalse(missing.success)
            self.assertEqual(missing.reason, "missing_state_sidecar")
        with mock.patch.object(
            handoff.BoozerSurface,
            "run_code",
            return_value={"success": False, "iota": 0.1, "G": 1.0e-6},
        ):
            failed = handoff.solve_packet_surface(
                self.packet.surface_path, field, tf_coils=[field.coils[0]]
            )
        self.assertFalse(failed.success)
        self.assertEqual(failed.reason, "boozer_solve_failed")

    def test_solve_packet_surface_nonfinite_state_never_raises(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            bs_path, surface_path, results_path, state_path = _copy_packet(
                self.directory, directory
            )
            state = _read(state_path)
            state["iota"] = float("nan")
            _write_json(state_path, state)
            _refresh_state_sha(results_path, state_path)
            field = load(str(bs_path))
            sidecar = handoff.solve_packet_surface(
                surface_path, field, tf_coils=[field.coils[0]]
            )
            self.assertFalse(sidecar.success)
            self.assertEqual(sidecar.reason, "nonfinite_state")
        field = load(str(self.packet.bs_path))
        for bad_iota, bad_G in ((float("nan"), self.packet.G), (self.packet.iota, float("inf"))):
            with self.subTest(bad_iota=bad_iota, bad_G=bad_G):
                with mock.patch.object(
                    handoff.BoozerSurface,
                    "run_code",
                    return_value={"success": True, "iota": bad_iota, "G": bad_G},
                ):
                    solved = handoff.solve_packet_surface(
                        self.packet.surface_path, field, tf_coils=[field.coils[0]]
                    )
                self.assertFalse(solved.success)
                self.assertEqual(solved.reason, "nonfinite_state")

    def test_solve_packet_surface_rejects_crossing_late_in_field_period(self):
        """A toroidal sine mode folds the section at 3/4 period but leaves zero clean."""
        surface = SurfaceXYZTensorFourier(
            nfp=3, stellsym=False, mpol=2, ntor=1,
            quadpoints_theta=np.arange(32) / 32,
        )
        # Z = 0.1 sin(theta) + a sin(2 theta) crosses itself for a > 0.05.
        surface.set("z(4,0)", 0.026)
        self.assertFalse(handoff.surface_self_intersecting(surface))
        surface.set("z(4,2)", -0.026)
        self.assertFalse(surface.is_self_intersecting(angle=0.0))
        self.assertTrue(surface.is_self_intersecting(angle=0.75 / surface.nfp))

        field = load(str(self.packet.bs_path))
        volume = Volume(surface)
        boozer = BoozerSurface(field, surface, volume, volume.J(), constraint_weight=1.0)
        with tempfile.TemporaryDirectory() as name:
            _, path, _, _ = _copy_packet(self.directory, name)
            boozer.save(str(path))
            with mock.patch.object(
                BoozerSurface, "run_code",
                return_value={"success": True, "iota": self.packet.iota, "G": self.packet.G},
            ):
                stopped = handoff.solve_packet_surface(path, field, tf_coils=[field.coils[0]])
        self.assertFalse(stopped.success)
        self.assertEqual(stopped.reason, "self_intersecting")

    def test_solve_packet_surface_self_intersection_is_fail_closed(self):
        field = load(str(self.packet.bs_path))
        with mock.patch.object(
            handoff.SurfaceXYZTensorFourier,
            "is_self_intersecting",
            side_effect=RuntimeError("This surface 'goes back' on itself."),
        ):
            stopped = handoff.solve_packet_surface(
                self.packet.surface_path, field, tf_coils=[field.coils[0]]
            )
        self.assertFalse(stopped.success)
        self.assertEqual(stopped.reason, "self_intersecting")
        with mock.patch.object(
            handoff.SurfaceXYZTensorFourier,
            "is_self_intersecting",
            side_effect=RuntimeError(
                "is_self_intersecting requires the ground package"
            ),
        ):
            with self.assertRaises(RuntimeError):
                handoff.solve_packet_surface(
                    self.packet.surface_path, field, tf_coils=[field.coils[0]]
                )

    def test_write_resume_packet_removes_files_when_load_back_fails(self):
        target = Path(self.directory) / "loadback"
        target.mkdir()
        field, boozer, result = _base_objects()
        with mock.patch.object(
            handoff, "load_resume_packet", side_effect=ValueError("bad packet")
        ):
            with self.assertRaises(ValueError):
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=float(result["iota"]),
                    G=float(result["G"]) if result["G"] != 0.0 else simsoptpp.MU0,
                    fields=_fields(),
                    stem="seed",
                    device=_spec(),
                )
        for name in (
            "biot_savart_opt.json",
            "results.json",
            "seed_boozer_surface.json",
            "seed_boozer_state.json",
        ):
            self.assertFalse((target / name).exists(), name)

    def test_wout_convention(self):
        convention = handoff.classify_wout(WOUT)
        self.assertEqual(convention.lane, "positive_ccw")
        self.assertEqual(handoff.expected_wout_lane(-1.0), "signed_cw")
        self.assertEqual(handoff.expected_wout_lane(1.0), "positive_ccw")
        with self.assertRaises(ValueError):
            handoff.expected_wout_lane(0.0)

    def test_mu0_formula(self):
        coil = Coil(_curve(4.0, 0.0), Current(2.0))
        value = handoff._signed_G_from_tf_currents([coil])
        self.assertEqual(value, simsoptpp.MU0 * 2.0)

    def test_toroidal_flux_label_range_on_packet_and_fields(self):
        for flux in (0.0, 0.5, 1.0):
            with self.subTest(flux=flux):
                fields = dataclasses.replace(_fields(), toroidal_flux_s=flux)
                packet = dataclasses.replace(self.packet, toroidal_flux_s=flux)
                self.assertEqual(fields.toroidal_flux_s, flux)
                self.assertEqual(packet.toroidal_flux_s, flux)
        for flux in (-0.1, 1.0000001, float("nan"), float("inf")):
            with self.subTest(flux=flux):
                with self.assertRaisesRegex(ValueError, "toroidal_flux_s"):
                    dataclasses.replace(_fields(), toroidal_flux_s=flux)
                with self.assertRaisesRegex(ValueError, "toroidal_flux_s"):
                    dataclasses.replace(self.packet, toroidal_flux_s=flux)

    def test_public_dataclasses_survive_pickle_deepcopy_asdict(self):
        objects = [
            handoff.CoilGroups(tf=(0, 1), banana=(1, 1)),
            handoff.WoutConvention(lane="signed_cw", rbtor=-1.0, phi_edge=-1.0),
            handoff.PacketSurface(None, None, None, False, "reason"),
            self.packet,
            _fields(),
        ]
        for value in objects:
            with self.subTest(value=type(value).__name__):
                self.assertEqual(pickle.loads(pickle.dumps(value)), value)
                self.assertEqual(copy.deepcopy(value), value)
                dataclasses.asdict(value)

    def test_tf_current_validation_on_write_and_load(self):
        """Finding 2: check actual serialized TF currents on write and reload."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            boozer = load(str(self.packet.surface_path))

            # 1. Declared +1 A while actual TF coil carries -1001 A (> 1000 A limit).
            bad_field = load(str(self.packet.bs_path))
            bad_field.coils[0].current.x = np.array([-1001.0])
            bad_fields = dataclasses.replace(_fields(), tf_current_A=1.0)
            with self.assertRaisesRegex(ValueError, "hard limit"):
                handoff.write_resume_packet(
                    root / "over_limit",
                    biot_savart=bad_field,
                    boozer_surface=boozer,
                    iota=self.packet.iota,
                    G=self.packet.G,
                    fields=bad_fields,
                    stem="seed",
                    device=_spec(),
                )

            # 2. Declared +1 A while actual TF coil carries -50 A (within limit, mismatched metadata).
            mismatch_field = load(str(self.packet.bs_path))
            mismatch_field.coils[0].current.x = np.array([-50.0])
            with self.assertRaisesRegex(ValueError, "declared TF_CURRENT_A"):
                handoff.write_resume_packet(
                    root / "mismatch_declared",
                    biot_savart=mismatch_field,
                    boozer_surface=boozer,
                    iota=self.packet.iota,
                    G=self.packet.G,
                    fields=dataclasses.replace(_fields(), tf_current_A=1.0),
                    stem="seed",
                    device=_spec(),
                )

            # 3. Multi-TF group with one mismatched TF coil rejected on write and on load.
            two_tf_coils = [
                Coil(_curve(4.0, 0.0), Current(100.0)),
                Coil(_curve(4.0, math.pi), Current(110.0)),
                Coil(_curve(2.8, 0.5), Current(200.0)),
            ]
            two_tf_fields = dataclasses.replace(
                _fields(),
                coil_groups=handoff.CoilGroups(tf=(0, 2), banana=(2, 1)),
                tf_current_A=100.0,
            )
            with self.assertRaisesRegex(ValueError, "declared TF_CURRENT_A"):
                handoff.write_resume_packet(
                    root / "multi_tf_write",
                    biot_savart=BiotSavart(two_tf_coils),
                    boozer_surface=boozer,
                    iota=self.packet.iota,
                    G=self.packet.G,
                    fields=two_tf_fields,
                    stem="seed",
                    device=_spec(),
                )

            # Valid 2-TF packet, then corrupt second TF coil on disk with matching SHA.
            two_tf_ok = [
                Coil(_curve(4.0, 0.0), Current(100.0)),
                Coil(_curve(4.0, math.pi), Current(100.0)),
                Coil(_curve(2.8, 0.5), Current(200.0)),
            ]
            valid_dir = root / "multi_tf_valid"
            valid_dir.mkdir()
            valid_pkt = handoff.write_resume_packet(
                valid_dir,
                biot_savart=BiotSavart(two_tf_ok),
                boozer_surface=boozer,
                iota=self.packet.iota,
                G=self.packet.G,
                fields=two_tf_fields,
                stem="seed",
                device=_spec(),
            )
            # 4. Stricter DeviceSpec on reload must reject actual TF current.
            with self.assertRaisesRegex(ValueError, "hard limit"):
                handoff.load_resume_packet(
                    valid_pkt.bs_path,
                    valid_pkt.surface_path,
                    allow_off_spec=True,
                    device=_spec(tf_current_hard_limit_a=50.0),
                )

            # Tamper second TF coil to 110 A and rehash biot_savart_opt.json in results.json.
            tampered_field = load(str(valid_pkt.bs_path))
            tampered_field.coils[1].current.x = np.array([110.0])
            tampered_field.save(str(valid_pkt.bs_path))
            results_data = _read(valid_pkt.results_path)
            results_data["BS_SHA256"] = hashlib.sha256(
                valid_pkt.bs_path.read_bytes()
            ).hexdigest()
            _write_json(valid_pkt.results_path, results_data)
            with self.assertRaisesRegex(ValueError, "declared TF_CURRENT_A"):
                handoff.load_resume_packet(
                    valid_pkt.bs_path,
                    valid_pkt.surface_path,
                    allow_off_spec=True,
                    device=_spec(),
                )

    def test_write_resume_packet_eloop_aborts_before_touching_live_files(self):
        """Round-7 advisory: real symlink loop (ELOOP) triggers Path.stat without mocks."""
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "eloop_target"
            target.mkdir()
            field = load(str(self.packet.bs_path))
            boozer = load(str(self.packet.surface_path))
            first = handoff.write_resume_packet(
                target,
                biot_savart=field,
                boozer_surface=boozer,
                iota=self.packet.iota,
                G=self.packet.G,
                fields=_fields(),
                stem="seed",
                device=_spec(),
            )
            bs_before = first.bs_path.read_bytes()
            loop_a = target / "seed_boozer_surface.json"
            loop_b = target / "_loop_partner.json"
            loop_a.unlink()
            os.symlink(loop_b.name, loop_a)
            os.symlink(loop_a.name, loop_b)
            # On Python 3.11+, Path.exists() silently returns False on ELOOP,
            # whereas Path.stat() raises OSError(errno.ELOOP).
            self.assertFalse(loop_a.exists())
            with self.assertRaises(OSError) as ctx:
                handoff.write_resume_packet(
                    target,
                    biot_savart=field,
                    boozer_surface=boozer,
                    iota=self.packet.iota,
                    G=self.packet.G,
                    fields=_fields(),
                    stem="seed",
                    device=_spec(),
                )
            self.assertEqual(ctx.exception.errno, errno.ELOOP)
            self.assertEqual(first.bs_path.read_bytes(), bs_before)


if __name__ == "__main__":
    unittest.main()
