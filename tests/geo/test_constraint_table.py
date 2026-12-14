"""Row table, scale rules and device spec of the coil-clearance ALM examples."""

import argparse
import ast
import dataclasses
import json
import sys
import tempfile
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
import constraint_table  # noqa: E402

# (unit, block, rule, fixed scale, live) of every row, in ROW_ORDER.
EXPECTED_ROWS = {
    "coil_coil_spacing": ("m", "geometry", "threshold", None, False),
    "coil_surface_spacing": ("m", "geometry", "threshold", None, False),
    "max_curvature": ("1/m", "geometry", "threshold", None, False),
    "coil_length_upper_bound": ("m", "geometry", "threshold", None, False),
    "coil_length_min": ("m", "geometry", "threshold", None, False),
    "poloidal_extent": ("rad", "geometry", "threshold", None, False),
    "width_min": ("m", "geometry", "threshold", None, False),
    "width_max": ("m", "geometry", "threshold", None, False),
    "self_intersect": ("m", "geometry", "threshold", None, False),
    "self_distance": ("m", "geometry", "threshold", None, False),
    "hardware_keepout": ("m", "geometry", "fixed", 1.0, False),
    "vessel_wall_band": ("m", "geometry", "fixed", 1.0, False),
    "banana_current_upper_bound": ("A", "current", "threshold", None, False),
    "lcfs_major_radius": ("m", "surface", "threshold", None, True),
    "lcfs_outboard_edge": ("m", "surface", "threshold", None, True),
    "lcfs_inboard_edge": ("m", "surface", "threshold", None, True),
    "lcfs_minor_radius": ("m", "surface", "threshold", None, True),
}
STAGE2_ROWS = (
    "coil_coil_spacing", "coil_surface_spacing", "max_curvature", "coil_length_upper_bound",
    "coil_length_min", "poloidal_extent", "width_min", "width_max", "self_distance",
    "hardware_keepout", "banana_current_upper_bound",
)
# sha256 of each stage's canonical scale-rules JSON, computed once and pinned.
PINNED_DIGESTS = {
    "stage2": "faf5a4cf3351be1e27cb2123e94c2f2abd31f9c3850b0e0db6ee53a866bdcd6d",
    "single_stage": "ac7117b8e294f4fd1bfbd24ee4a61b0062faa8ee1db5c682e7c4e780be8661ba",
}
SYNTHETIC_SPEC = {
    "tf_current_hard_limit_a": 1000.0,
    "banana_current_hard_limit_a": 1000.0,
    "coil_length_target_m": 2.0,
    "coil_length_hard_limit_m": 3.0,
    "coil_length_min_fraction": 0.5,
    "coil_coil_min_dist_m": 0.5,
    "coil_plasma_min_dist_m": 0.5,
    "channel_width_binormal_m": 0.5,
    "channel_depth_normal_m": 0.5,
    "single_filament_min_bend_radius_m": 0.5,
    "finite_build_numfilaments_n": 2,
    "finite_build_numfilaments_b": 3,
    "finite_build_gapsize_n_m": 0.5,
    "finite_build_gapsize_b_m": 0.5,
    "width_min_m": 0.5,
    "width_max_m": 2.0,
    "poloidal_extent_half_width_rad": 0.5,
    "hardware_keepout_safety_margin_m": 0.5,
    "vacuum_vessel_major_radius_m": 3.0,
    "vacuum_vessel_minor_radius_m": 2.0,
    "winding_surface_major_radius_m": 3.0,
    "winding_minor_radius_m": 2.0,
    "tf_current_default_a": -1000.0,
    "banana_current_default_a": 1000.0,
    "volume_target_m3": 2.0,
    "toroidal_flux_wb": 0.5,
    "pack_width_binormal_m": 0.5,
    "pack_depth_normal_m": 0.5,
}


def _raw(rows, values, thresholds, n=3):
    values = np.asarray(values, dtype=np.float64)
    grads = np.arange(1.0, 1.0 + values.size * n).reshape(values.size, n)
    return alm_adapter.RawEvaluation(
        base_value=1.25, base_grad=np.ones(n), row_names=tuple(rows), values=values, grads=grads,
        hard_values=values, dual_update_values=values, thresholds=thresholds, rejected=False,
        diagnostics={},
    )


@pytest.mark.parametrize("stage", ["stage2", "single_stage"])
def test_equal_relative_breach_gives_equal_alm_terms(stage):
    # A 10% breach of each row; thresholds that are powers of two make 0.1 * t / t
    # round to exactly 0.1 for both rows.
    thresholds = {"coil_coil_spacing": 0.5, "max_curvature": 4.0}
    rows = ("coil_coil_spacing", "max_curvature")
    raw = _raw(rows, [0.1 * thresholds[name] for name in rows], thresholds)
    terms = alm_adapter.augmented_terms(raw, stage, np.array([0.25, 0.25]), 2.0)
    assert terms.normalized_values[0] == terms.normalized_values[1] == 0.1
    assert terms.term_by_row[0] == terms.term_by_row[1]
    assert terms.dual_update[0] == terms.dual_update[1]
    assert terms.positive_shift[0] == terms.positive_shift[1]
    assert terms.scale_sources == ("threshold:coil_coil_spacing", "threshold:max_curvature")


def test_row_order_stage_rows_and_attributes():
    assert constraint_table.ROW_ORDER == tuple(EXPECTED_ROWS)
    for name, (unit, block, rule, fixed, live) in EXPECTED_ROWS.items():
        row = constraint_table.CONSTRAINT_ROWS[name]
        assert (row.name, row.unit, row.block.value, row.rule.value, row.fixed_scale, row.live_threshold) == (
            name, unit, block, rule, fixed, live)
    assert constraint_table.STAGE_ROWS["stage2"] == STAGE2_ROWS
    assert constraint_table.STAGE_ROWS["single_stage"] == tuple(
        name for name in EXPECTED_ROWS if name != "self_distance")
    for rows in constraint_table.STAGE_ROWS.values():
        positions = [constraint_table.ROW_ORDER.index(name) for name in rows]
        assert positions == sorted(set(positions))
    with pytest.raises(TypeError):
        constraint_table.CONSTRAINT_ROWS["width_min"] = None
    assert constraint_table.ACTIVITY_TOLERANCE_FRACTION == 1e-3


@pytest.mark.parametrize("stage", ["stage2", "single_stage"])
def test_scale_rules_digest_is_pinned(stage):
    digest = constraint_table.scale_rules_digest(stage)
    assert digest == PINNED_DIGESTS[stage]
    assert len(digest) == 64 and digest == digest.lower()


def test_digest_schema_literal_equals_adapter_schema_version():
    assert constraint_table._SCALE_RULES_SCHEMA == alm_adapter.ALM_SCHEMA_VERSION


def _row_variants(row):
    other_block = next(block for block in constraint_table.Block if block is not row.block)
    yield dataclasses.replace(row, unit=row.unit + "x")
    yield dataclasses.replace(row, block=other_block)
    yield dataclasses.replace(row, live_threshold=not row.live_threshold)
    if row.rule is constraint_table.ScaleRule.FIXED:
        yield dataclasses.replace(row, fixed_scale=2.0)
        yield dataclasses.replace(row, rule=constraint_table.ScaleRule.THRESHOLD, fixed_scale=None)
    else:
        yield dataclasses.replace(row, rule=constraint_table.ScaleRule.FIXED, fixed_scale=1.0)


@pytest.mark.parametrize("stage", ["stage2", "single_stage"])
def test_scale_rules_digest_changes_with_every_rule_input(stage, monkeypatch):
    base = constraint_table.scale_rules_digest(stage)
    for name in constraint_table.STAGE_ROWS[stage]:
        for variant in _row_variants(constraint_table.CONSTRAINT_ROWS[name]):
            rows = dict(constraint_table.CONSTRAINT_ROWS)
            rows[name] = variant
            with monkeypatch.context() as patch:
                patch.setattr(constraint_table, "CONSTRAINT_ROWS", MappingProxyType(rows))
                assert constraint_table.scale_rules_digest(stage) != base, (name, variant)
    with monkeypatch.context() as patch:
        patch.setattr(constraint_table, "ACTIVITY_TOLERANCE_FRACTION", 3e-3)
        assert constraint_table.scale_rules_digest(stage) != base
    with monkeypatch.context() as patch:
        stage_rows = dict(constraint_table.STAGE_ROWS)
        stage_rows[stage] = stage_rows[stage][:-1]
        patch.setattr(constraint_table, "STAGE_ROWS", MappingProxyType(stage_rows))
        assert constraint_table.scale_rules_digest(stage) != base
    with monkeypatch.context() as patch:
        patch.setattr(constraint_table, "_SCALE_RULES_SCHEMA", "alm_normalized_constraints_v3")
        assert constraint_table.scale_rules_digest(stage) != base
    assert constraint_table.scale_rules_digest(stage) == base


@pytest.mark.parametrize("value", [1e-12, 1e6])
def test_threshold_range_edges_are_accepted(value):
    resolved = constraint_table.resolve_rows("stage2", ("max_curvature",), {"max_curvature": value})
    assert resolved.scales[0] == value
    assert resolved.activity_tolerances[0] == constraint_table.ACTIVITY_TOLERANCE_FRACTION * value
    for array in (resolved.thresholds, resolved.scales, resolved.activity_tolerances):
        assert array.dtype == np.float64 and not array.flags.writeable


@pytest.mark.parametrize(
    "value", [np.nextafter(1e-12, 0.0), np.nextafter(1e6, np.inf), 0.0, -1.0, np.nan, np.inf, True, "1.0"]
)
def test_threshold_outside_range_or_type_is_rejected(value):
    with pytest.raises(ValueError, match="max_curvature"):
        constraint_table.resolve_rows("stage2", ("max_curvature",), {"max_curvature": value})


def test_resolve_rows_fixed_rule_provenance_and_explicit_tolerances():
    names = ("coil_coil_spacing", "hardware_keepout")
    thresholds = {"coil_coil_spacing": 0.3, "hardware_keepout": 0.7}
    # Single stage: a row without a key gets the fraction of its scale.
    resolved = constraint_table.resolve_rows(
        "single_stage", names, thresholds, activity_tolerances={"coil_coil_spacing": 0.0625})
    assert resolved.scales.tolist() == [0.3, 1.0]
    assert resolved.thresholds.tolist() == [0.3, 0.7]
    assert resolved.activity_tolerances.tolist() == [0.0625, constraint_table.ACTIVITY_TOLERANCE_FRACTION]
    # Stage 2: a mapping must hold every row.
    with pytest.raises(ValueError, match="missing row 'hardware_keepout'"):
        constraint_table.resolve_rows("stage2", names, thresholds, activity_tolerances={"coil_coil_spacing": 0.0625})
    resolved = constraint_table.resolve_rows(
        "stage2", names, thresholds, activity_tolerances={"coil_coil_spacing": 0.0625, "hardware_keepout": 0.75})
    assert resolved.activity_tolerances.tolist() == [0.0625, 0.75]
    assert resolved.sources == ("threshold:coil_coil_spacing", "fixed:hardware_keepout")
    assert resolved.blocks == ("geometry", "geometry")
    for tolerance in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="activity_tolerances"):
            constraint_table.resolve_rows(
                "stage2", ("coil_coil_spacing",), {"coil_coil_spacing": 0.3},
                activity_tolerances={"coil_coil_spacing": tolerance},
            )


@pytest.mark.parametrize(
    "stage, names, message",
    [
        ("stage2", ("max_curvature", "coil_coil_spacing"), "ROW_ORDER"),
        ("stage2", ("max_curvature", "max_curvature"), "duplicate"),
        ("single_stage", ("self_distance",), "self_distance"),
        ("stage2", (name for name in ("max_curvature",)), "sequence"),
        ("stage2", "max_curvature", "sequence"),
        ("stage3", ("max_curvature",), "stage"),
    ],
)
def test_resolve_rows_rejects_bad_names(stage, names, message):
    with pytest.raises(ValueError, match=message):
        constraint_table.resolve_rows(stage, names, {"max_curvature": 1.0, "coil_coil_spacing": 1.0})


def test_resolve_rows_threshold_keys_and_zero_rows():
    with pytest.raises(ValueError, match="missing row 'max_curvature'"):
        constraint_table.resolve_rows("stage2", ("max_curvature",), {})
    with pytest.raises(ValueError, match="not a constraint row"):
        constraint_table.resolve_rows("stage2", ("max_curvature",), {"max_curvature": 1.0, "typo": 1.0})
    empty = constraint_table.resolve_rows("single_stage", (), {})
    assert empty.names == () and empty.scales.shape == (0,)


def _write_spec(directory, content):
    path = Path(directory) / "synthetic_device_spec.json"
    path.write_text(json.dumps(content) if isinstance(content, dict) else content)
    return path


def test_device_spec_loads_synthetic_values_and_derived_members():
    with tempfile.TemporaryDirectory() as directory:
        spec = constraint_table.load_device_spec(_write_spec(directory, SYNTHETIC_SPEC))
    assert dataclasses.asdict(spec) == SYNTHETIC_SPEC
    assert constraint_table.DEVICE_SPEC_FIELDS == tuple(SYNTHETIC_SPEC)
    assert spec.max_curvature_inv_m == 4.0
    assert spec.coil_length_min_m == 1.0
    assert spec.lcfs_outboard_edge_cap_m(3.0, 2.0) == 4.5
    assert spec.lcfs_inboard_edge_cap_m(3.0, 2.0) == 1.5
    assert isinstance(spec.finite_build_numfilaments_n, int)


@pytest.mark.parametrize(
    "change, field",
    [
        ({"surplus_m": 2.0}, "surplus_m"),
        ({"width_max_m": None}, "width_max_m"),
        ({"coil_length_target_m": True}, "coil_length_target_m"),
        ({"tf_current_hard_limit_a": float("nan")}, "tf_current_hard_limit_a"),
        ({"toroidal_flux_wb": float("inf")}, "toroidal_flux_wb"),
        ({"winding_minor_radius_m": 0.0}, "winding_minor_radius_m"),
        ({"coil_coil_min_dist_m": -0.5}, "coil_coil_min_dist_m"),
        ({"finite_build_numfilaments_b": 3.0}, "finite_build_numfilaments_b"),
        ({"finite_build_numfilaments_n": True}, "finite_build_numfilaments_n"),
        ({"width_min_m": 2.0}, "width_min_m"),
        ({"pack_depth_normal_m": "0.5"}, "pack_depth_normal_m"),
    ],
)
def test_device_spec_errors_name_the_field(change, field):
    content = {**SYNTHETIC_SPEC, **change}
    if change.get(field, 0) is None:
        del content[field]
    with tempfile.TemporaryDirectory() as directory:
        path = _write_spec(directory, content)
        with pytest.raises(ValueError, match=field):
            constraint_table.load_device_spec(path)


def test_device_spec_path_and_cli():
    parser = argparse.ArgumentParser()
    constraint_table.add_device_spec_argument(parser)
    with tempfile.TemporaryDirectory() as directory:
        with pytest.raises(ValueError, match="regular file"):
            constraint_table.load_device_spec(directory)
        with pytest.raises(ValueError, match="JSON object"):
            constraint_table.load_device_spec(_write_spec(directory, "[1.0]"))
        args = parser.parse_args(["--device-spec", str(_write_spec(directory, SYNTHETIC_SPEC))])
        spec = constraint_table.device_spec_from_args(args, required_for="keep-out")
    assert spec.width_max_m == 2.0
    assert constraint_table.device_default(None, spec, "width_max_m", feature="--width-max") == 2.0
    assert constraint_table.device_default(0.25, None, "width_max_m", feature="--width-max") == 0.25
    bare = parser.parse_args([])
    assert constraint_table.device_spec_from_args(bare) is None
    with pytest.raises(ValueError, match="--device-spec is required for keep-out"):
        constraint_table.device_spec_from_args(bare, required_for="keep-out")
    with pytest.raises(ValueError, match="--device-spec is required for --width-max"):
        constraint_table.device_default(None, None, "width_max_m", feature="--width-max")


def test_adapter_has_no_row_names():
    tree = ast.parse(Path(alm_adapter.__file__).read_text())
    constants = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)}
    assert not constants & set(constraint_table.ROW_ORDER)
