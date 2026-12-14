"""Schemas and synthetic writers for the coil-clearance keep-out exports.

An export is bound to the sha256 of its manifest and, optionally, to the GLB it
was derived from. A measured agreement records how far the in-loop proxy reads
from the CAD oracle per hardware group; positive means the proxy is optimistic
(it reports more clearance than CAD), the unsafe direction. Agreements are
private measurements, so :data:`EXPORT_AGREEMENTS` ships empty and a run adds
them from a file it owns.

The two synthetic writers emit files in the same formats the real exporters
use, so tests and public examples load them through the production path. They
write only into a caller-supplied directory and never into the repository.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

KeepoutBackend = Literal["none", "point_cloud", "sdf"]
KEEPOUT_BACKENDS: Final[tuple[str, ...]] = ("none", "point_cloud", "sdf")
ClearancePolicy = Literal["validated", "measured_correction"]
CLEARANCE_POLICIES: Final[tuple[str, ...]] = ("validated", "measured_correction")

_POSITIVE_MIN: Final[float] = 1e-12
_POSITIVE_MAX: Final[float] = 1e6
_SHA256_CHARS: Final[str] = "0123456789abcdef"
_KINDS: Final[frozenset[str]] = frozenset({"sdf", "point_cloud"})
_AGREEMENT_FIELDS: Final[tuple[str, ...]] = (
    "export",
    "kind",
    "default_required_clearance_m",
    "in_loop_minus_cad_m",
    "measured_at",
)


def _checked_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _checked_positive(name: str, value: object) -> float:
    number = _checked_real(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _checked_clearance(name: str, value: object) -> float | None:
    return None if value is None else _checked_positive(name, value)


def _checked_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string; got {value!r}")
    if "/" in value or "\\" in value:
        raise ValueError(f"{name} must not contain a path separator; got {value!r}")
    return value


def _checked_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        char not in _SHA256_CHARS for char in value
    ):
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters; got {value!r}")
    return value


def _checked_float_array(name: str, value: object, *, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real array; got dtype {raw.dtype}")
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions; got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite; got a non-finite entry")
    return array


def _checked_path(name: str, value: object) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path; got {value!r}")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"{name} must name an existing regular file; got {str(value)!r}")
    return path


def _checked_agreement_mapping(name: str, value: object) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping from group label to metres; got {value!r}")
    if not value:
        raise ValueError(f"{name} must not be empty")
    checked: dict[str, float] = {}
    for label, distance in value.items():
        if not isinstance(label, str) or not label:
            raise ValueError(f"{name} group labels must be non-empty strings; got {label!r}")
        checked[label] = _checked_real(f"{name}[{label!r}]", distance)
    return MappingProxyType(checked)


@dataclasses.dataclass(frozen=True)
class ExportAgreement:
    """One export's measured in-loop-minus-CAD minimum gap per group, in m.

    ``in_loop_minus_cad_m`` is the worst over the audited poses. Positive values
    mean the proxy reported more clearance than CAD, so the keep-out must add
    them to the requested clearance. ``measured_at`` is provenance text and
    must not carry a path.
    """

    export: str
    kind: Literal["sdf", "point_cloud"]
    default_required_clearance_m: float | None
    in_loop_minus_cad_m: Mapping[str, float]
    measured_at: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "export", _checked_text("export", self.export))
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be 'sdf' or 'point_cloud'; got {self.kind!r}")
        object.__setattr__(
            self,
            "default_required_clearance_m",
            _checked_clearance("default_required_clearance_m", self.default_required_clearance_m),
        )
        object.__setattr__(
            self,
            "in_loop_minus_cad_m",
            _checked_agreement_mapping("in_loop_minus_cad_m", self.in_loop_minus_cad_m),
        )
        object.__setattr__(self, "measured_at", _checked_text("measured_at", self.measured_at))


# Private measurements never live in code on this branch.
EXPORT_AGREEMENTS: Mapping[str, ExportAgreement] = MappingProxyType({})


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _agreement_from_mapping(label: str, content: object) -> ExportAgreement:
    if not isinstance(content, dict):
        raise ValueError(f"agreement {label!r} must be a JSON object")
    for key in content:
        if key not in _AGREEMENT_FIELDS:
            raise ValueError(f"agreement {label!r} has unknown field {key!r}")
    for key in _AGREEMENT_FIELDS:
        if key not in content:
            raise ValueError(f"agreement {label!r} is missing field {key!r}")
    return ExportAgreement(
        export=content["export"],
        kind=content["kind"],
        default_required_clearance_m=content["default_required_clearance_m"],
        in_loop_minus_cad_m=content["in_loop_minus_cad_m"],
        measured_at=content["measured_at"],
    )


def load_agreement_file(path: str | os.PathLike) -> Mapping[str, ExportAgreement]:
    """Read a JSON object keyed by export sha256 and validate every entry."""
    agreement_path = _checked_path("path", path)
    with agreement_path.open("r", encoding="utf-8") as handle:
        content = json.load(handle, object_pairs_hook=_reject_duplicate_pairs)
    if not isinstance(content, dict):
        raise ValueError("agreement file must hold a JSON object keyed by export sha256")
    agreements: dict[str, ExportAgreement] = {}
    for key, value in content.items():
        digest = _checked_sha256("agreement key", key)
        agreements[digest] = _agreement_from_mapping(digest, value)
    return MappingProxyType(agreements)


def merge_agreements(
    base: Mapping[str, ExportAgreement], extra: Mapping[str, ExportAgreement]
) -> Mapping[str, ExportAgreement]:
    """Union of two agreement maps; a key present in both raises ValueError."""
    if not isinstance(base, Mapping) or not isinstance(extra, Mapping):
        raise ValueError("agreements must be mappings keyed by export sha256")
    merged: dict[str, ExportAgreement] = {}
    for label, mapping in (("base", base), ("extra", extra)):
        for key, agreement in mapping.items():
            digest = _checked_sha256(f"{label} agreement key", key)
            if not isinstance(agreement, ExportAgreement):
                raise ValueError(f"{label}[{digest}] must be an ExportAgreement")
            if digest in merged:
                raise ValueError(f"agreement key {digest} is present in both maps")
            merged[digest] = agreement
    return MappingProxyType(merged)


def sha256_file(path: str | os.PathLike) -> str:
    """Streaming lowercase sha256 of an existing regular file."""
    file_path = _checked_path("path", path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class GlbBinding:
    """The sha256 of the GLB checked against an export, and whether one was given."""

    sha256: str | None
    verified: bool

    def __post_init__(self) -> None:
        if self.sha256 is not None:
            object.__setattr__(self, "sha256", _checked_sha256("sha256", self.sha256))
        if not isinstance(self.verified, bool):
            raise ValueError(f"verified must be a bool; got {self.verified!r}")


def verify_glb_binding(
    recorded_glb_sha256: str | None, glb_path: str | os.PathLike | None
) -> GlbBinding:
    """Check a live GLB against an export's recorded GLB sha256.

    Without ``glb_path`` nothing is verified. With one, the file is hashed and
    must equal the recorded digest; the GLB is never parsed.
    """
    if recorded_glb_sha256 is not None:
        recorded_glb_sha256 = _checked_sha256("recorded_glb_sha256", recorded_glb_sha256)
    if glb_path is None:
        return GlbBinding(None, False)
    live_sha = sha256_file(glb_path)
    if recorded_glb_sha256 != live_sha:
        raise ValueError(
            "GLB sha256 does not match the export's recorded GLB sha256; "
            f"recorded {recorded_glb_sha256!r}, live {live_sha!r}"
        )
    return GlbBinding(live_sha, True)


@dataclasses.dataclass(frozen=True)
class SyntheticSdfShape:
    """An analytic shape for a synthetic SDF export.

    ``center_m`` is in machine metres. For a sphere every ``size_m`` entry is
    the radius; for a box the entries are the half extents.
    """

    kind: Literal["sphere", "box"]
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.kind not in {"sphere", "box"}:
            raise ValueError(f"kind must be 'sphere' or 'box'; got {self.kind!r}")
        center = tuple(
            _checked_real(f"center_m[{index}]", value) for index, value in enumerate(self.center_m)
        )
        size = tuple(
            _checked_positive(f"size_m[{index}]", value) for index, value in enumerate(self.size_m)
        )
        if len(center) != 3 or len(size) != 3:
            raise ValueError("center_m and size_m must each hold three entries")
        if self.kind == "sphere" and not (size[0] == size[1] == size[2]):
            raise ValueError("a sphere needs one equal radius in every size_m entry")
        object.__setattr__(self, "center_m", center)
        object.__setattr__(self, "size_m", size)


def _write_json(path: Path, content: object) -> None:
    path.write_text(
        json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_synthetic_point_cloud_export(
    out_dir: Path,
    *,
    groups: Mapping[str, np.ndarray],
    recorded_min_distance_m: float,
) -> Path:
    """Write ``synthetic_cloud.json`` from caller-given grouped points.

    The synthetic file uses the donor point-cloud schema with a unit sample
    spacing, so each point weighs 1 m^2. Every group must hold at least one
    finite (N, 3) point array.
    """
    directory = Path(out_dir)
    if not directory.is_dir():
        raise ValueError(f"out_dir must be an existing directory; got {str(out_dir)!r}")
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must be a non-empty mapping from label to points")
    recorded = _checked_positive("recorded_min_distance_m", recorded_min_distance_m)
    if any(not isinstance(label, str) for label in groups):
        raise ValueError("group labels must be non-empty strings")
    payload_groups = []
    for label in sorted(groups):
        if not isinstance(label, str) or not label:
            raise ValueError(f"group labels must be non-empty strings; got {label!r}")
        points = _checked_float_array(f"groups[{label!r}]", groups[label], ndim=2)
        if points.shape[1] != 3 or points.shape[0] < 1:
            raise ValueError(f"groups[{label!r}] must have shape (N, 3) with N >= 1")
        payload_groups.append({"label": label, "points": points.tolist()})
    content = {
        "schema_version": 1,
        "frame": "machine_metres_zup",
        "units": "m",
        "spacing_m": 1.0,
        "recommended_min_distance_m": recorded,
        "groups": payload_groups,
        "provenance": {"glb_sha256": None},
    }
    path = directory / "synthetic_cloud.json"
    _write_json(path, content)
    return path


def _analytic_shape_distance(shape: SyntheticSdfShape, points: np.ndarray) -> np.ndarray:
    offset = points - np.asarray(shape.center_m, dtype=np.float64)
    if shape.kind == "sphere":
        return np.linalg.norm(offset, axis=1) - float(shape.size_m[0])
    half = np.asarray(shape.size_m, dtype=np.float64)
    outside = np.maximum(np.abs(offset) - half, 0.0)
    inside = np.minimum(np.max(np.abs(offset) - half, axis=1), 0.0)
    return np.linalg.norm(outside, axis=1) + inside


def _sdf_grid(shape: SyntheticSdfShape, margin: float) -> tuple[np.ndarray, np.ndarray, float]:
    center = np.asarray(shape.center_m, dtype=np.float64)
    half = np.asarray(shape.size_m, dtype=np.float64)
    extent = half + 2.0 * margin
    spacing = max(float(np.max(extent)) / 10.0, _POSITIVE_MIN)
    counts = np.maximum(np.ceil(extent / spacing).astype(int), 2)
    axes = [center[axis] - counts[axis] * spacing + spacing * np.arange(2 * counts[axis] + 1) for axis in range(3)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape((-1, 3))
    grid = _analytic_shape_distance(shape, mesh).reshape(tuple(2 * counts + 1))
    origin = np.array([axis[0] for axis in axes], dtype=np.float64)
    return np.ascontiguousarray(grid), origin, spacing


def write_synthetic_sdf_export(
    out_dir: Path,
    *,
    groups: Mapping[str, SyntheticSdfShape],
    safety_margin_m: float,
    error_budget_m: float,
) -> Path:
    """Write ``synthetic_sdf.json`` and ``synthetic_sdf.npz`` for analytic shapes.

    The data grid is dense (every node stores the exact analytic distance), the
    declared margins are ``safety_margin_m + error_budget_m``, and the
    ``e_sweep_sample_m`` budget equals ``error_budget_m``. Returns the manifest
    path.
    """
    directory = Path(out_dir)
    if not directory.is_dir():
        raise ValueError(f"out_dir must be an existing directory; got {str(out_dir)!r}")
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must be a non-empty mapping from label to a shape")
    safety = _checked_positive("safety_margin_m", safety_margin_m)
    error = _checked_positive("error_budget_m", error_budget_m)
    effective = _checked_positive("effective_margin_m", safety + error)
    narrow_band = _checked_positive("narrow_band_m", max(4.0 * effective, effective + error))
    if any(not isinstance(label, str) for label in groups):
        raise ValueError("group labels must be non-empty strings")
    group_specs = []
    fields: dict[str, np.ndarray] = {}
    for index, label in enumerate(sorted(groups)):
        if not isinstance(label, str) or not label:
            raise ValueError(f"group labels must be non-empty strings; got {label!r}")
        shape = groups[label]
        if not isinstance(shape, SyntheticSdfShape):
            raise ValueError(f"groups[{label!r}] must be a SyntheticSdfShape")
        grid, origin, spacing = _sdf_grid(shape, narrow_band)
        field_key = f"field_{index}"
        fields[field_key] = grid
        group_specs.append(
            {
                "label": label,
                "origin_m": origin.tolist(),
                "spacing_m": float(spacing),
                "shape": list(grid.shape),
                "field_key": field_key,
                "effective_margin_m": effective,
                "narrow_band_m": narrow_band,
                "sign_method": "analytic_signed_distance",
            }
        )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **fields)
    data_bytes = buffer.getvalue()
    data_path = directory / "synthetic_sdf.npz"
    data_path.write_bytes(data_bytes)
    total = error
    manifest = {
        "schema_version": 1,
        "kind": "hardware_sdf",
        "frame": "machine_metres_zup",
        "units": "m",
        "data_file": data_path.name,
        "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
        "safety_margin_m": safety,
        "effective_margin_m": effective,
        "narrow_band_m": narrow_band,
        "error_budget_m": {
            "e_sweep_sample_m": error,
            "e_grid_m": 0.0,
            "e_sign_m": 0.0,
            "e_mesh_m": 0.0,
            "e_oracle_mapping_m": 0.0,
            "e_total_m": total,
        },
        "static_hardware_keys": sorted(str(label) for label in groups),
        "groups": group_specs,
        "provenance": {"glb_sha256": None},
    }
    path = directory / "synthetic_sdf.json"
    _write_json(path, manifest)
    return path
