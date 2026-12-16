"""Stage-2 to single-stage resume packet, warm-start state and wout convention.

This module is the only owner of the packet file names, JSON keys, schema
version, sha256 checks, legacy acceptance and WOUT lane classification. A
schema-1 packet is ``biot_savart_opt.json``, ``results.json``,
``<stem>_boozer_surface.json`` and ``<stem>_boozer_state.json``; a schema-0
packet is the 22-key legacy metadata plus the same three data files and a
``{iota, G, I}`` state sidecar. Units: currents amperes, lengths metres, angles
radians; the stored toroidal flux is the dimensionless VMEC flux label s.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import numpy as np
import simsoptpp
from scipy.io import netcdf_file

import constraint_table
from simsopt._core.optimizable import Optimizable, load
from simsopt.field import BiotSavart
from simsopt.geo import SurfaceXYZTensorFourier, Volume
from simsopt.geo.boozersurface import BoozerSurface

RESUME_PACKET_SCHEMA_VERSION: Final[int] = 1
CHECKPOINT_SEED_SIDECAR_FILENAME: Final[str] = "checkpoint_seed_sidecar.json"
_CHECKPOINT_SEED_ARTIFACT_KIND: Final[str] = "single_stage_checkpoint_seed"
_CHECKPOINT_SEED_SCHEMA_VERSION: Final[int] = 1
_BS_FILENAME: Final[str] = "biot_savart_opt.json"
_RESULTS_FILENAME: Final[str] = "results.json"
_STATE_SCHEMA_VERSION: Final[int] = 1
_WOUT_LANES: Final[tuple[str, ...]] = ("signed_cw", "positive_ccw")
_POSITIVE_MIN: Final[float] = 1e-12
_POSITIVE_MAX: Final[float] = 1e6

_LEGACY_RESULT_KEYS: Final[tuple[str, ...]] = (
    "BOOZER_CURRENT_CONVENTION",
    "COIL_GROUPS",
    "COIL_WINDING_SURFACE_MAJOR_RADIUS_M",
    "COIL_WINDING_SURFACE_MINOR_RADIUS_M",
    "COIL_WINDING_SURFACE_R0_COEFFICIENT_M",
    "FINITE_CURRENT_MODE",
    "FLIP_BANANA",
    "MAJOR_RADIUS",
    "NUM_BANANA_COILS",
    "NUM_PROXY_COILS",
    "NUM_TF_COILS",
    "NUM_VF_COILS",
    "PILOT_METADATA_NOTE",
    "PROXY_PLASMA_CURRENT_A",
    "SOURCE_PATH",
    "SOURCE_SHA256",
    "TF_CURRENT_A",
    "TOROIDAL_FLUX",
    "VF_CURRENT_A",
    "banana_init_current_A",
    "banana_surf_radius",
    "order",
)
_SCHEMA1_RESULT_KEYS: Final[tuple[str, ...]] = (
    "RESUME_PACKET_SCHEMA_VERSION",
    "TF_CURRENT_A",
    "MAJOR_RADIUS",
    "TOROIDAL_FLUX",
    "banana_surf_radius",
    "order",
    "banana_init_current_A",
    "FLIP_BANANA",
    "COIL_GROUPS",
    "NUM_TF_COILS",
    "NUM_BANANA_COILS",
    "NUM_PROXY_COILS",
    "NUM_VF_COILS",
    "FINITE_CURRENT_MODE",
    "BOOZER_CURRENT_CONVENTION",
    "PROXY_PLASMA_CURRENT_A",
    "VF_CURRENT_A",
    "COIL_WINDING_SURFACE_MAJOR_RADIUS_M",
    "COIL_WINDING_SURFACE_MINOR_RADIUS_M",
    "COIL_WINDING_SURFACE_R0_COEFFICIENT_M",
    "WOUT_CONVENTION",
    "WOUT_OFF_SPEC",
    "WOUT_SHA256",
    "BS_SHA256",
    "SURFACE_SHA256",
    "STATE_SHA256",
    "CC_THRESHOLD",
    "CURVATURE_THRESHOLD",
)


@dataclasses.dataclass(frozen=True)
class CoilGroups:
    """Contiguous coil layout: ``(start, count)`` for TF and banana groups."""

    tf: tuple[int, int]
    banana: tuple[int, int]

    def __post_init__(self) -> None:
        for label, group in (("tf", self.tf), ("banana", self.banana)):
            if not isinstance(group, tuple) or len(group) != 2:
                raise ValueError(f"coil_groups.{label} must be a (start, count) pair")
            start, count = group
            if isinstance(start, (bool, np.bool_)) or not isinstance(start, int):
                raise ValueError(f"coil_groups.{label}.start must be an int; got {start!r}")
            if isinstance(count, (bool, np.bool_)) or not isinstance(count, int):
                raise ValueError(f"coil_groups.{label}.count must be an int; got {count!r}")
            if start < 0 or count < 1:
                raise ValueError(f"coil_groups.{label} needs start >= 0 and count >= 1")
        if self.tf[0] != 0 or self.banana[0] != self.tf[1]:
            raise ValueError("coil_groups must be contiguous from 0 with tf first")

    @property
    def total(self) -> int:
        """Total number of coils in the packet."""
        return self.tf[1] + self.banana[1]

    def json_payload(self) -> list[dict[str, object]]:
        """The ``COIL_GROUPS`` list; proxy and VF groups are present with count 0."""
        return [
            {"role": "tf", "start": self.tf[0], "count": self.tf[1]},
            {"role": "banana", "start": self.banana[0], "count": self.banana[1]},
            {"role": "proxy", "start": self.total, "count": 0},
            {"role": "vf", "start": self.total, "count": 0},
        ]


@dataclasses.dataclass(frozen=True)
class WoutConvention:
    """Sign lane and toroidal-flux values read from a VMEC wout, SI units."""

    lane: Literal["signed_cw", "positive_ccw"]
    rbtor: float
    phi_edge: float


@dataclasses.dataclass(frozen=True)
class ResumePacket:
    """Validated metadata and file identities of one resume packet.

    Every constructor call checks the device-independent rules of the packet
    contract; :func:`load_resume_packet` additionally checks the coil payload,
    file digests and the device current limits. ``schema_version`` 0 is the
    legacy packet and 1 is written by this branch. ``toroidal_flux_s`` is the
    dimensionless VMEC flux label s in [0, 1].
    """

    schema_version: int
    bs_path: Path
    results_path: Path
    surface_path: Path
    state_path: Path
    bs_sha256: str
    results_sha256: str
    surface_sha256: str
    state_sha256: str
    tf_current_A: float
    major_radius_m: float
    toroidal_flux_s: float
    banana_surf_radius_m: float
    order: int
    banana_init_current_A: float
    flip_banana: bool
    coil_groups: CoilGroups
    winding_major_radius_m: float
    winding_minor_radius_m: float
    winding_r0_coefficient_m: float
    iota: float
    G: float
    wout_convention: str | None
    wout_off_spec: bool | None
    cc_threshold_m: float | None
    curvature_threshold_inv_m: float | None

    def __post_init__(self) -> None:
        schema = _int_value("schema_version", self.schema_version, 0, 1)
        if not isinstance(self.coil_groups, CoilGroups):
            raise ValueError("coil_groups must be a CoilGroups")
        for name in ("bs_path", "results_path", "surface_path", "state_path"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        for name, value in (
            ("bs_sha256", self.bs_sha256),
            ("results_sha256", self.results_sha256),
            ("surface_sha256", self.surface_sha256),
            ("state_sha256", self.state_sha256),
        ):
            _sha256_value(name, value)
        tf_current = _real_value("tf_current_A", self.tf_current_A)
        if tf_current == 0.0:
            raise ValueError("tf_current_A must be nonzero")
        _positive_value("major_radius_m", self.major_radius_m)
        _flux_label_value("toroidal_flux_s", self.toroidal_flux_s)
        _positive_value("banana_surf_radius_m", self.banana_surf_radius_m)
        _int_value("order", self.order, 1, 64)
        _real_value("banana_init_current_A", self.banana_init_current_A)
        _bool_value("flip_banana", self.flip_banana)
        _positive_value("winding_major_radius_m", self.winding_major_radius_m)
        _positive_value("winding_minor_radius_m", self.winding_minor_radius_m)
        _positive_value("winding_r0_coefficient_m", self.winding_r0_coefficient_m)
        _real_value("iota", self.iota)
        _real_value("G", self.G)
        if schema == 0:
            for name, value in (
                ("wout_convention", self.wout_convention),
                ("wout_off_spec", self.wout_off_spec),
                ("cc_threshold_m", self.cc_threshold_m),
                ("curvature_threshold_inv_m", self.curvature_threshold_inv_m),
            ):
                if value is not None:
                    raise ValueError(f"{name} must be None for a schema-0 packet")
            return
        if self.wout_convention not in _WOUT_LANES:
            raise ValueError(
                f"wout_convention must be one of {_WOUT_LANES}; got {self.wout_convention!r}"
            )
        _bool_value("wout_off_spec", self.wout_off_spec)
        expected = expected_wout_lane(tf_current)
        if self.wout_off_spec != (self.wout_convention != expected):
            raise ValueError(
                "wout_off_spec must equal (wout_convention != expected_wout_lane(tf_current_A))"
            )
        _positive_value("cc_threshold_m", self.cc_threshold_m)
        _positive_value("curvature_threshold_inv_m", self.curvature_threshold_inv_m)


@dataclasses.dataclass(frozen=True)
class ResumePacketFields:
    """Writer inputs the packet cannot derive from the coil and surface files.

    ``wout_path`` names the Stage-2 equilibrium; the writer classifies its lane
    and stores only its sha256. ``cc_threshold_m`` and
    ``curvature_threshold_inv_m`` are provenance in metres and 1/metres;
    ``toroidal_flux_s`` is the dimensionless VMEC flux label s in [0, 1].
    """

    tf_current_A: float
    major_radius_m: float
    toroidal_flux_s: float
    banana_surf_radius_m: float
    order: int
    banana_init_current_A: float
    flip_banana: bool
    coil_groups: CoilGroups
    winding_major_radius_m: float
    winding_minor_radius_m: float
    winding_r0_coefficient_m: float
    wout_path: Path
    cc_threshold_m: float
    curvature_threshold_inv_m: float

    def __post_init__(self) -> None:
        current = _real_value("tf_current_A", self.tf_current_A)
        if current == 0.0:
            raise ValueError("tf_current_A must be nonzero")
        _positive_value("major_radius_m", self.major_radius_m)
        _flux_label_value("toroidal_flux_s", self.toroidal_flux_s)
        _positive_value("banana_surf_radius_m", self.banana_surf_radius_m)
        _int_value("order", self.order, 1, 64)
        _real_value("banana_init_current_A", self.banana_init_current_A)
        _bool_value("flip_banana", self.flip_banana)
        if not isinstance(self.coil_groups, CoilGroups):
            raise ValueError("coil_groups must be a CoilGroups")
        _positive_value("winding_major_radius_m", self.winding_major_radius_m)
        _positive_value("winding_minor_radius_m", self.winding_minor_radius_m)
        _positive_value("winding_r0_coefficient_m", self.winding_r0_coefficient_m)
        object.__setattr__(self, "wout_path", Path(self.wout_path))
        _positive_value("cc_threshold_m", self.cc_threshold_m)
        _positive_value("curvature_threshold_inv_m", self.curvature_threshold_inv_m)


@dataclasses.dataclass(frozen=True)
class PacketSurface:
    """Outcome of re-solving a packet's input surface for a new coil set.

    ``success`` is True only for a converged, non-self-intersecting solve with
    finite nonzero ``iota`` and ``G``. ``reason`` is a short neutral token when
    it is False and None otherwise.
    """

    boozer_surface: BoozerSurface | None
    iota: float | None
    G: float | None
    success: bool
    reason: str | None


def _real_value(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _finite_state_value(value: object) -> float | None:
    """A finite real value from a state file, or None for a nonfinite/non-number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _positive_value(name: str, value: object) -> float:
    number = _real_value(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _flux_label_value(name: str, value: object) -> float:
    number = _real_value(name, value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]; got {value!r}")
    return number


def _int_value(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int; got {value!r}")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]; got {value!r}")
    return number


def _bool_value(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def _sha256_value(name: str, value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters; got {value!r}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_file(name: str, value: object) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path; got {value!r}")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"{name} must name an existing regular file; got {str(value)!r}")
    return path


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object; got {type(value).__name__}")
    return value


def _required(mapping: Mapping[str, object], key: str) -> object:
    if key not in mapping:
        raise ValueError(f"{key} is missing")
    return mapping[key]


def _json_payload(path: Path) -> Mapping[str, object]:
    content = json.loads(path.read_text(encoding="utf-8"))
    return _mapping(content, path.name)


def _state_sidecar_path(surface_path: Path) -> Path:
    if surface_path.name.endswith("_boozer_surface.json"):
        return surface_path.with_name(
            surface_path.name.removesuffix("_boozer_surface.json") + "_boozer_state.json"
        )
    return surface_path.with_name(surface_path.name + ".boozer_state.json")


def _iter_json_objects(value: object):
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _iter_json_objects(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_json_objects(child)


def _validate_vacuum_payload(
    *,
    finite_current_mode: object,
    boozer_convention: object,
    num_proxy: int,
    num_vf: int,
    proxy_current: object,
    vf_current: object,
    state_I: object,
    surface_payload: Mapping[str, object] | None,
) -> None:
    """Every vacuum-only rule of decision A5, in one place."""
    if finite_current_mode != "vacuum":
        raise ValueError(f"FINITE_CURRENT_MODE must be 'vacuum'; got {finite_current_mode!r}")
    if boozer_convention != "mu0":
        raise ValueError(
            f"BOOZER_CURRENT_CONVENTION must be 'mu0'; got {boozer_convention!r}"
        )
    if num_proxy != 0 or num_vf != 0:
        raise ValueError(
            f"NUM_PROXY_COILS and NUM_VF_COILS must be 0; got {num_proxy} and {num_vf}"
        )
    if _real_value("PROXY_PLASMA_CURRENT_A", proxy_current) != 0.0:
        raise ValueError("PROXY_PLASMA_CURRENT_A must be 0.0 for a vacuum packet")
    if _real_value("VF_CURRENT_A", vf_current) != 0.0:
        raise ValueError("VF_CURRENT_A must be 0.0 for a vacuum packet")
    if _real_value("state I", state_I) != 0.0:
        raise ValueError("state I must be 0.0 for a vacuum packet")
    if surface_payload is None:
        return
    if "I" in surface_payload:
        raise ValueError("Boozer surface JSON must not carry an I key")
    finite_i = [
        item
        for item in _iter_json_objects(surface_payload)
        if item.get("@class") == "BoozerSurfaceFiniteI"
        or item.get("@module") == "banana_opt.boozer_finite_current"
    ]
    if finite_i:
        raise ValueError("Boozer surface JSON must be a plain BoozerSurface, not finite-current")
    for item in _iter_json_objects(surface_payload):
        if item.get("@class") == "BoozerSurface" and "I" in item:
            raise ValueError("Boozer surface JSON must not carry an I key")


def _parse_coil_groups(value: object) -> CoilGroups:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("COIL_GROUPS must be a non-empty list")
    entries: dict[str, tuple[int, int]] = {}
    cursor = 0
    for entry in value:
        entry_map = _mapping(entry, "COIL_GROUPS entry")
        if set(entry_map) != {"role", "start", "count"}:
            raise ValueError("COIL_GROUPS entries must have exactly role, start and count")
        role = entry_map["role"]
        if not isinstance(role, str) or role not in ("tf", "banana", "proxy", "vf"):
            raise ValueError(f"COIL_GROUPS role must be tf, banana, proxy or vf; got {role!r}")
        if role in entries:
            raise ValueError(f"COIL_GROUPS repeats role {role!r}")
        start = _int_value("COIL_GROUPS start", entry_map["start"], 0, 10**9)
        count = _int_value("COIL_GROUPS count", entry_map["count"], 0, 10**9)
        if start != cursor:
            raise ValueError(f"COIL_GROUPS is not contiguous at role {role!r}")
        if role in ("tf", "banana") and count < 1:
            raise ValueError(f"COIL_GROUPS {role} count must be >= 1")
        if role in ("proxy", "vf") and count != 0:
            raise ValueError(f"COIL_GROUPS {role} count must be 0 for a vacuum packet")
        entries[role] = (start, count)
        cursor = start + count
    if "tf" not in entries or "banana" not in entries:
        raise ValueError("COIL_GROUPS must contain tf and banana groups")
    return CoilGroups(tf=entries["tf"], banana=entries["banana"])


def _full_groups(groups: CoilGroups) -> dict[str, int]:
    return {
        "tf": groups.tf[1],
        "banana": groups.banana[1],
        "proxy": 0,
        "vf": 0,
    }


def expected_wout_lane(tf_current_A: float) -> str:
    """Lane the sign of ``tf_current_A`` requires: negative CW, positive CCW."""
    current = _real_value("tf_current_A", tf_current_A)
    if current < 0.0:
        return "signed_cw"
    if current > 0.0:
        return "positive_ccw"
    raise ValueError("tf_current_A must have nonzero sign")


def _signed_lane(value: float, field_name: str) -> str:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} is not finite")
    if value < 0.0:
        return "signed_cw"
    if value > 0.0:
        return "positive_ccw"
    raise ValueError(f"{field_name} has zero sign")


def classify_wout(path) -> WoutConvention:
    """Read ``rbtor`` and the last ``phi`` value from a VMEC wout netCDF file.

    The two signs must agree; their common lane is returned with the values.
    """
    wout_path = _checked_file("path", path)
    try:
        with netcdf_file(str(wout_path), "r", mmap=False) as handle:
            if "rbtor" not in handle.variables:
                raise ValueError("rbtor is missing from the wout")
            rbtor_data = handle.variables["rbtor"].data.copy()
            if rbtor_data.size != 1:
                raise ValueError("rbtor is not scalar")
            rbtor = float(rbtor_data.reshape(-1)[0])
            if "phi" not in handle.variables:
                raise ValueError("phi is missing from the wout")
            phi_data = handle.variables["phi"].data.copy()
            if phi_data.ndim != 1:
                raise ValueError("phi is not 1-D")
            phi_edge = float(phi_data[-1])
    except (FileNotFoundError, OSError) as error:
        raise ValueError(f"cannot read wout: {str(path)!r}") from error
    rbtor_lane = _signed_lane(rbtor, "rbtor")
    phi_lane = _signed_lane(phi_edge, "phi_edge")
    if rbtor_lane != phi_lane:
        raise ValueError(
            f"wout convention signs disagree: rbtor={rbtor:g}, phi_edge={phi_edge:g}"
        )
    return WoutConvention(lane=rbtor_lane, rbtor=rbtor, phi_edge=phi_edge)


def _signed_G_from_tf_currents(tf_coils) -> float:
    """``G = mu0 * sum_signed(I_TF)``, the vacuum Boozer G seed in tesla-metres."""
    coils = tuple(tf_coils)
    if not coils:
        raise ValueError("signed Boozer G needs a non-empty TF coil bundle")
    if len({id(coil) for coil in coils}) != len(coils):
        raise ValueError("tf_coils contains duplicate coils")
    currents = []
    for coil in coils:
        if not hasattr(coil, "current"):
            raise ValueError("tf_coils must contain coils with a current")
        currents.append(_real_value("TF coil current", coil.current.get_value()))
    return float(simsoptpp.MU0) * float(sum(currents))


def _plain_boozer_payload(surface_path: Path) -> Mapping[str, object]:
    payload = _json_payload(surface_path)
    _validate_vacuum_payload(
        finite_current_mode="vacuum",
        boozer_convention="mu0",
        num_proxy=0,
        num_vf=0,
        proxy_current=0.0,
        vf_current=0.0,
        state_I=0.0,
        surface_payload=payload,
    )
    return payload


def _validate_coil_group_currents(
    biotsavart: BiotSavart,
    groups: CoilGroups,
    declared_tf_current_A: float,
    device: constraint_table.DeviceSpec,
) -> None:
    """Validate every actual TF and banana coil current against metadata and limits."""
    declared_lane = expected_wout_lane(declared_tf_current_A)
    for coil in biotsavart.coils[groups.tf[0] : groups.tf[0] + groups.tf[1]]:
        current = _real_value("TF coil current", coil.current.get_value())
        if current == 0.0:
            raise ValueError("a TF coil current must be nonzero")
        if abs(current) > device.tf_current_hard_limit_a:
            raise ValueError(
                "a TF coil current exceeds the DeviceSpec TF current hard limit"
            )
        if expected_wout_lane(current) != declared_lane:
            raise ValueError(
                "a TF coil current sign disagrees with declared TF_CURRENT_A"
            )
        if not math.isclose(
            current, float(declared_tf_current_A), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                "a TF coil current disagrees with declared TF_CURRENT_A"
            )
    for coil in biotsavart.coils[
        groups.banana[0] : groups.banana[0] + groups.banana[1]
    ]:
        current = _real_value("banana coil current", coil.current.get_value())
        if abs(current) > device.banana_current_hard_limit_a:
            raise ValueError(
                "a banana coil current exceeds the DeviceSpec banana current hard limit"
            )


def load_resume_packet(
    bs_path,
    surface_path,
    *,
    allow_off_spec: bool,
    device,
) -> ResumePacket:
    """Read and validate a schema-1 or legacy schema-0 resume packet.

    ``allow_off_spec`` must be True for a packet whose WOUT lane disagrees with
    its TF-current sign. Every violation raises ``ValueError`` naming the key
    or file. The returned packet stores no ``SOURCE_PATH`` or
    ``PILOT_METADATA_NOTE`` content.
    """
    _bool_value("allow_off_spec", allow_off_spec)
    if not isinstance(device, constraint_table.DeviceSpec):
        raise ValueError("device must be a constraint_table.DeviceSpec")
    bs_file = _checked_file("bs_path", bs_path)
    surface_file = _checked_file("surface_path", surface_path)
    results_file = bs_file.with_name(_RESULTS_FILENAME)
    if not results_file.is_file():
        raise ValueError(f"results.json is missing next to {bs_file.name!r}")
    state_file = _state_sidecar_path(surface_file)
    if not state_file.is_file():
        raise ValueError(f"state sidecar is missing for {surface_file.name!r}")

    raw = _json_payload(results_file)
    if "RESUME_PACKET_SCHEMA_VERSION" in raw:
        schema = _int_value(
            "RESUME_PACKET_SCHEMA_VERSION", raw["RESUME_PACKET_SCHEMA_VERSION"], 1, 1
        )
        for key in raw:
            if key not in _SCHEMA1_RESULT_KEYS:
                raise ValueError(f"{key} is not a schema-1 resume packet key")
        for key in _SCHEMA1_RESULT_KEYS:
            _required(raw, key)
    else:
        schema = 0
        for key in raw:
            if key not in _LEGACY_RESULT_KEYS:
                raise ValueError(f"{key} is not a legacy resume packet key")
        for key in _LEGACY_RESULT_KEYS:
            _required(raw, key)

    tf_current = _real_value("TF_CURRENT_A", raw["TF_CURRENT_A"])
    if tf_current == 0.0:
        raise ValueError("TF_CURRENT_A must be nonzero")
    if abs(tf_current) > device.tf_current_hard_limit_a:
        raise ValueError("TF_CURRENT_A exceeds the DeviceSpec TF current hard limit")
    major_radius = _positive_value("MAJOR_RADIUS", raw["MAJOR_RADIUS"])
    toroidal_flux = _flux_label_value("TOROIDAL_FLUX", raw["TOROIDAL_FLUX"])
    banana_surf_radius = _positive_value("banana_surf_radius", raw["banana_surf_radius"])
    order = _int_value("order", raw["order"], 1, 64)
    banana_current = _real_value("banana_init_current_A", raw["banana_init_current_A"])
    if abs(banana_current) > device.banana_current_hard_limit_a:
        raise ValueError(
            "banana_init_current_A exceeds the DeviceSpec banana current hard limit"
        )
    flip_banana = _bool_value("FLIP_BANANA", raw["FLIP_BANANA"])
    groups = _parse_coil_groups(raw["COIL_GROUPS"])
    counts = _full_groups(groups)
    for role, key in (
        ("tf", "NUM_TF_COILS"),
        ("banana", "NUM_BANANA_COILS"),
        ("proxy", "NUM_PROXY_COILS"),
        ("vf", "NUM_VF_COILS"),
    ):
        if _int_value(key, raw[key], 0, 10**9) != counts[role]:
            raise ValueError(f"{key} must equal the COIL_GROUPS {role} count")
    _validate_vacuum_payload(
        finite_current_mode=raw["FINITE_CURRENT_MODE"],
        boozer_convention=raw["BOOZER_CURRENT_CONVENTION"],
        num_proxy=counts["proxy"],
        num_vf=counts["vf"],
        proxy_current=raw["PROXY_PLASMA_CURRENT_A"],
        vf_current=raw["VF_CURRENT_A"],
        state_I=0.0,
        surface_payload=None,
    )
    winding_major = _positive_value(
        "COIL_WINDING_SURFACE_MAJOR_RADIUS_M",
        raw["COIL_WINDING_SURFACE_MAJOR_RADIUS_M"],
    )
    winding_minor = _positive_value(
        "COIL_WINDING_SURFACE_MINOR_RADIUS_M",
        raw["COIL_WINDING_SURFACE_MINOR_RADIUS_M"],
    )
    winding_r0 = _positive_value(
        "COIL_WINDING_SURFACE_R0_COEFFICIENT_M",
        raw["COIL_WINDING_SURFACE_R0_COEFFICIENT_M"],
    )
    if schema == 0:
        if "SOURCE_SHA256" in raw:
            _sha256_value("SOURCE_SHA256", raw["SOURCE_SHA256"])
        wout_convention = None
        wout_off_spec = None
        cc_threshold = None
        curvature_threshold = None
    else:
        wout_convention = raw["WOUT_CONVENTION"]
        if wout_convention not in _WOUT_LANES:
            raise ValueError(
                f"WOUT_CONVENTION must be one of {_WOUT_LANES}; got {wout_convention!r}"
            )
        wout_off_spec = _bool_value("WOUT_OFF_SPEC", raw["WOUT_OFF_SPEC"])
        if wout_off_spec != (wout_convention != expected_wout_lane(tf_current)):
            raise ValueError(
                "WOUT_OFF_SPEC must equal (WOUT_CONVENTION != expected_wout_lane(TF_CURRENT_A))"
            )
        if wout_off_spec and not allow_off_spec:
            raise ValueError("WOUT_OFF_SPEC is true; pass --allow-off-spec to load this packet")
        _sha256_value("WOUT_SHA256", raw["WOUT_SHA256"])
        cc_threshold = _positive_value("CC_THRESHOLD", raw["CC_THRESHOLD"])
        curvature_threshold = _positive_value(
            "CURVATURE_THRESHOLD", raw["CURVATURE_THRESHOLD"]
        )

    bs_sha = _sha256_file(bs_file)
    if schema == 1 and _sha256_value("BS_SHA256", raw["BS_SHA256"]) != bs_sha:
        raise ValueError("BS_SHA256 does not match biot_savart_opt.json")
    surface_sha = _sha256_file(surface_file)
    if schema == 1 and _sha256_value("SURFACE_SHA256", raw["SURFACE_SHA256"]) != surface_sha:
        raise ValueError("SURFACE_SHA256 does not match the surface file")
    state_sha = _sha256_file(state_file)
    if schema == 1 and _sha256_value("STATE_SHA256", raw["STATE_SHA256"]) != state_sha:
        raise ValueError("STATE_SHA256 does not match the state sidecar")
    state = _json_payload(state_file)
    iota = _real_value("iota", _required(state, "iota"))
    if iota == 0.0:
        raise ValueError("iota must be nonzero")
    G = _real_value("G", _required(state, "G"))
    if G == 0.0:
        raise ValueError("G must be nonzero")
    if schema == 1:
        if _int_value("schema_version", _required(state, "schema_version"), 1, 1) != 1:
            raise ValueError("state schema_version must be 1")
        surface_name = _required(state, "surface_file")
        if not isinstance(surface_name, str) or surface_name != surface_file.name:
            raise ValueError(
                f"state surface_file must equal {surface_file.name!r}; got {surface_name!r}"
            )
    _validate_vacuum_payload(
        finite_current_mode=raw["FINITE_CURRENT_MODE"],
        boozer_convention=raw["BOOZER_CURRENT_CONVENTION"],
        num_proxy=counts["proxy"],
        num_vf=counts["vf"],
        proxy_current=raw["PROXY_PLASMA_CURRENT_A"],
        vf_current=raw["VF_CURRENT_A"],
        state_I=_required(state, "I"),
        surface_payload=_plain_boozer_payload(surface_file),
    )

    biotsavart = load(str(bs_file))
    if not isinstance(biotsavart, BiotSavart):
        raise ValueError("biot_savart_opt.json must hold a BiotSavart")
    if len(biotsavart.coils) != groups.total:
        raise ValueError(
            "COIL_GROUPS total must equal the number of coils in biot_savart_opt.json"
        )
    _validate_coil_group_currents(biotsavart, groups, tf_current, device)

    return ResumePacket(
        schema_version=schema,
        bs_path=bs_file,
        results_path=results_file,
        surface_path=surface_file,
        state_path=state_file,
        bs_sha256=bs_sha,
        results_sha256=_sha256_file(results_file),
        surface_sha256=surface_sha,
        state_sha256=state_sha,
        tf_current_A=tf_current,
        major_radius_m=major_radius,
        toroidal_flux_s=toroidal_flux,
        banana_surf_radius_m=banana_surf_radius,
        order=order,
        banana_init_current_A=banana_current,
        flip_banana=flip_banana,
        coil_groups=groups,
        winding_major_radius_m=winding_major,
        winding_minor_radius_m=winding_minor,
        winding_r0_coefficient_m=winding_r0,
        iota=iota,
        G=G,
        wout_convention=wout_convention,
        wout_off_spec=wout_off_spec,
        cc_threshold_m=cc_threshold,
        curvature_threshold_inv_m=curvature_threshold,
    )


def _temp_path(target: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=f".tmp{target.suffix}",
    )
    os.close(descriptor)
    return Path(name)


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _save_temp(optimizable: Optimizable, target: Path) -> Path:
    temp = _temp_path(target)
    try:
        optimizable.save(str(temp))
        _fsync_file(temp)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return temp


def _write_temp_json(payload: Mapping[str, object], target: Path) -> Path:
    temp = _temp_path(target)
    try:
        content = json.dumps(
            payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True
        )
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return temp


def _fsync_directory(directory: Path) -> None:
    flags = getattr(os, "O_RDONLY", None)
    if flags is None or os.name == "nt":
        return
    dir_fd = os.open(directory, flags | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _publish_and_verify(
    temporary: Mapping[Path, Path],
    backup_dir: Path,
    directory: Path,
    verify,
    unrecovered: list[Path],
):
    """Replace target files, fsync parent dir, and verify with resilient rollback.

    Pre-existing targets are backed up into ``backup_dir`` before any rename.
    On ANY failure or ``KeyboardInterrupt`` during replacement, directory fsync,
    or final verification, every target is restored independently so a persistent
    permission error on one target never blocks restoring the remaining targets;
    any target that could not be restored is recorded in ``unrecovered`` so the
    caller preserves ``backup_dir`` on disk.
    """
    backups: dict[Path, Path] = {}
    for index, target in enumerate(temporary):
        try:
            target.stat()
        except FileNotFoundError:
            continue
        backup = backup_dir / f"backup_{index}_{target.name}"
        shutil.copy2(target, backup)
        backups[target] = backup
    try:
        for target, temp in temporary.items():
            os.replace(temp, target)
        _fsync_directory(directory)
        return verify()
    except BaseException:
        for target in reversed(list(temporary)):
            backup = backups.get(target)
            if backup is not None:
                try:
                    try:
                        if target.is_file() and target.read_bytes() == backup.read_bytes():
                            continue
                    except OSError:
                        pass
                    os.replace(backup, target)
                except BaseException:
                    unrecovered.append(target)
            else:
                try:
                    target.unlink(missing_ok=True)
                except BaseException:
                    unrecovered.append(target)
        for temp in temporary.values():
            try:
                temp.unlink(missing_ok=True)
            except BaseException:
                pass
        raise


def write_resume_packet(
    out_dir,
    *,
    biot_savart,
    boozer_surface,
    iota: float,
    G: float,
    fields: ResumePacketFields,
    stem: str,
    device,
) -> ResumePacket:
    """Write a schema-1 packet atomically and return it as loaded back.

    The four final names are ``biot_savart_opt.json``, ``results.json``,
    ``<stem>_boozer_surface.json`` and ``<stem>_boozer_state.json``. Every file
    is staged in the same folder and renamed into place; a failed write leaves
    no partial packet. No absolute path is stored. The return value comes from
    :func:`load_resume_packet` with ``allow_off_spec=True`` so a packet that
    does not validate is never reported as written.
    """
    if not isinstance(biot_savart, BiotSavart):
        raise ValueError("biot_savart must be a BiotSavart")
    if not isinstance(boozer_surface, BoozerSurface):
        raise ValueError("boozer_surface must be a BoozerSurface")
    if not isinstance(fields, ResumePacketFields):
        raise ValueError("fields must be a ResumePacketFields")
    if not isinstance(device, constraint_table.DeviceSpec):
        raise ValueError("device must be a constraint_table.DeviceSpec")
    iota_value = _real_value("iota", iota)
    if iota_value == 0.0:
        raise ValueError("iota must be nonzero")
    G_value = _real_value("G", G)
    if G_value == 0.0:
        raise ValueError("G must be nonzero")
    if not isinstance(stem, str) or not stem or Path(stem).name != stem:
        raise ValueError(f"stem must be a non-empty file stem; got {stem!r}")
    if fields.coil_groups.total != len(biot_savart.coils):
        raise ValueError(
            "fields.coil_groups total must equal the number of coils in biot_savart"
        )
    if abs(fields.tf_current_A) > device.tf_current_hard_limit_a:
        raise ValueError("tf_current_A exceeds the DeviceSpec TF current hard limit")
    if abs(fields.banana_init_current_A) > device.banana_current_hard_limit_a:
        raise ValueError(
            "banana_init_current_A exceeds the DeviceSpec banana current hard limit"
        )
    _validate_coil_group_currents(
        biot_savart, fields.coil_groups, fields.tf_current_A, device
    )
    wout_path = _checked_file("fields.wout_path", fields.wout_path)
    convention = classify_wout(wout_path)
    wout_off_spec = convention.lane != expected_wout_lane(fields.tf_current_A)

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    bs_target = directory / _BS_FILENAME
    results_target = directory / _RESULTS_FILENAME
    surface_target = directory / f"{stem}_boozer_surface.json"
    state_target = _state_sidecar_path(surface_target)

    staging_root = Path(
        tempfile.mkdtemp(prefix=".resume_packet_staging.", dir=str(directory))
    )
    backup_dir = staging_root / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    unrecovered: list[Path] = []
    try:
        staged_bs = staging_root / bs_target.name
        staged_results = staging_root / results_target.name
        staged_surface = staging_root / surface_target.name
        staged_state = staging_root / state_target.name

        bs_temp = _save_temp(biot_savart, staged_bs)
        os.replace(bs_temp, staged_bs)
        surface_temp = _save_temp(boozer_surface, staged_surface)
        os.replace(surface_temp, staged_surface)
        state_temp = _write_temp_json(
            {
                "schema_version": _STATE_SCHEMA_VERSION,
                "surface_file": surface_target.name,
                "iota": iota_value,
                "G": G_value,
                "I": 0.0,
            },
            staged_state,
        )
        os.replace(state_temp, staged_state)
        bs_sha = _sha256_file(staged_bs)
        surface_sha = _sha256_file(staged_surface)
        state_sha = _sha256_file(staged_state)
        groups = fields.coil_groups
        payload = {
            "RESUME_PACKET_SCHEMA_VERSION": RESUME_PACKET_SCHEMA_VERSION,
            "TF_CURRENT_A": float(fields.tf_current_A),
            "MAJOR_RADIUS": float(fields.major_radius_m),
            "TOROIDAL_FLUX": float(fields.toroidal_flux_s),
            "banana_surf_radius": float(fields.banana_surf_radius_m),
            "order": int(fields.order),
            "banana_init_current_A": float(fields.banana_init_current_A),
            "FLIP_BANANA": bool(fields.flip_banana),
            "COIL_GROUPS": groups.json_payload(),
            "NUM_TF_COILS": groups.tf[1],
            "NUM_BANANA_COILS": groups.banana[1],
            "NUM_PROXY_COILS": 0,
            "NUM_VF_COILS": 0,
            "FINITE_CURRENT_MODE": "vacuum",
            "BOOZER_CURRENT_CONVENTION": "mu0",
            "PROXY_PLASMA_CURRENT_A": 0.0,
            "VF_CURRENT_A": 0.0,
            "COIL_WINDING_SURFACE_MAJOR_RADIUS_M": float(fields.winding_major_radius_m),
            "COIL_WINDING_SURFACE_MINOR_RADIUS_M": float(fields.winding_minor_radius_m),
            "COIL_WINDING_SURFACE_R0_COEFFICIENT_M": float(fields.winding_r0_coefficient_m),
            "WOUT_CONVENTION": convention.lane,
            "WOUT_OFF_SPEC": bool(wout_off_spec),
            "WOUT_SHA256": _sha256_file(wout_path),
            "BS_SHA256": bs_sha,
            "SURFACE_SHA256": surface_sha,
            "STATE_SHA256": state_sha,
            "CC_THRESHOLD": float(fields.cc_threshold_m),
            "CURVATURE_THRESHOLD": float(fields.curvature_threshold_inv_m),
        }
        results_temp = _write_temp_json(payload, staged_results)
        os.replace(results_temp, staged_results)
        # Validate the staged packet BEFORE touching any live target file so a
        # validation error can never destroy previously valid artifacts.
        load_resume_packet(
            staged_bs, staged_surface, allow_off_spec=True, device=device
        )
        return _publish_and_verify(
            {
                bs_target: staged_bs,
                surface_target: staged_surface,
                results_target: staged_results,
                state_target: staged_state,
            },
            backup_dir,
            directory,
            lambda: load_resume_packet(
                bs_target, surface_target, allow_off_spec=True, device=device
            ),
            unrecovered,
        )
    finally:
        if not unrecovered:
            shutil.rmtree(staging_root, ignore_errors=True)


def _clone_surface(surface: SurfaceXYZTensorFourier) -> SurfaceXYZTensorFourier:
    copied = SurfaceXYZTensorFourier(
        mpol=int(surface.mpol),
        ntor=int(surface.ntor),
        stellsym=bool(surface.stellsym),
        nfp=int(surface.nfp),
        quadpoints_phi=np.asarray(surface.quadpoints_phi, dtype=float).copy(),
        quadpoints_theta=np.asarray(surface.quadpoints_theta, dtype=float).copy(),
    )
    copied.set_dofs(np.asarray(surface.get_dofs(), dtype=float).copy())
    return copied


_SURFACE_GOES_BACK_ERROR_FRAGMENT: Final[str] = "surface 'goes back' on itself"


def surface_self_intersecting(surface) -> bool:
    """Screen a solved surface for crossings over one field period.

    A crossing or a section that doubles back rejects the surface. Other
    errors propagate. Clean samples cannot exclude folds between sections.
    """
    # Four sections per shortest toroidal wavelength, one for axisymmetry.
    # is_self_intersecting forwards angle to cross_section in turns.
    sections = max(1, 4 * surface.ntor)
    try:
        return any(
            surface.is_self_intersecting(angle=i / (sections * surface.nfp))
            for i in range(sections)
        )
    except Exception as error:
        if _SURFACE_GOES_BACK_ERROR_FRAGMENT not in str(error):
            raise
        return True


def solve_packet_surface(
    input_surface_path,
    biot_savart,
    *,
    tf_coils,
) -> PacketSurface:
    """Re-solve a packet's solved input surface for a new vacuum coil set.

    The input is a plain ``BoozerSurface`` JSON with its state sidecar. The
    copied surface keeps the input discretisation, volume label and target; the
    solve is vacuum least-squares, seeded from the sidecar's ``iota`` and ``G``.
    A missing sidecar, a solve that does not converge, a self-intersecting
    result, or a nonfinite or zero ``iota``/``G`` (from the sidecar or the
    solve) returns ``success=False`` with a short reason instead of raising.
    """
    if not isinstance(biot_savart, BiotSavart):
        raise ValueError("biot_savart must be a BiotSavart")
    surface_path = _checked_file("input_surface_path", input_surface_path)
    state_path = _state_sidecar_path(surface_path)
    if not state_path.is_file():
        return PacketSurface(None, None, None, False, "missing_state_sidecar")
    state = _json_payload(state_path)
    iota = _finite_state_value(_required(state, "iota"))
    G = _finite_state_value(_required(state, "G"))
    if iota is None or G is None or iota == 0.0 or G == 0.0:
        return PacketSurface(None, None, None, False, "nonfinite_state")
    _validate_vacuum_payload(
        finite_current_mode="vacuum",
        boozer_convention="mu0",
        num_proxy=0,
        num_vf=0,
        proxy_current=0.0,
        vf_current=0.0,
        state_I=_required(state, "I"),
        surface_payload=_plain_boozer_payload(surface_path),
    )
    loaded = load(str(surface_path))
    if not isinstance(loaded, BoozerSurface):
        raise ValueError("input_surface_path must hold a BoozerSurface")
    if not isinstance(loaded.surface, SurfaceXYZTensorFourier):
        raise ValueError("input Boozer surface must use SurfaceXYZTensorFourier")
    seed_G = _signed_G_from_tf_currents(tf_coils)
    if (seed_G < 0.0) != (G < 0.0):
        return PacketSurface(None, None, None, False, "G_sign_mismatch_with_tf_bundle")
    copied = _clone_surface(loaded.surface)
    volume = Volume(copied)
    constraint_weight = 1.0 if loaded.constraint_weight is None else loaded.constraint_weight
    boozer_surface = BoozerSurface(
        biot_savart,
        copied,
        volume,
        float(loaded.targetlabel),
        constraint_weight,
        options={"verbose": False},
    )
    try:
        result = boozer_surface.run_code(iota, G=G)
    except Exception as error:
        return PacketSurface(
            boozer_surface, None, None, False, f"boozer_solve_raised:{type(error).__name__}"
        )
    solved_iota = None if result is None else result.get("iota")
    solved_G = None if result is None else result.get("G")
    success = bool(result is not None and result.get("success", False))
    if not success:
        return PacketSurface(boozer_surface, solved_iota, solved_G, False, "boozer_solve_failed")
    if _finite_state_value(solved_iota) is None or _finite_state_value(solved_G) is None:
        return PacketSurface(boozer_surface, None, None, False, "nonfinite_state")
    if float(solved_iota) == 0.0 or float(solved_G) == 0.0:
        return PacketSurface(boozer_surface, solved_iota, solved_G, False, "nonfinite_state")
    if surface_self_intersecting(copied):
        return PacketSurface(
            boozer_surface, solved_iota, solved_G, False, "self_intersecting"
        )
    return PacketSurface(boozer_surface, float(solved_iota), float(solved_G), True, None)


def resume_packet_results_fields(packet: ResumePacket) -> dict[str, object]:
    """The consuming run's result keys for a resume packet; no paths."""
    if not isinstance(packet, ResumePacket):
        raise ValueError("packet must be a ResumePacket")
    return {
        "RESUME_PACKET_SCHEMA_VERSION": int(packet.schema_version),
        "RESUME_BS_SHA256": packet.bs_sha256,
        "RESUME_RESULTS_SHA256": packet.results_sha256,
        "RESUME_SURFACE_SHA256": packet.surface_sha256,
        "RESUME_STATE_SHA256": packet.state_sha256,
        "TF_CURRENT_A": float(packet.tf_current_A),
        "MAJOR_RADIUS": float(packet.major_radius_m),
        "TOROIDAL_FLUX": float(packet.toroidal_flux_s),
        "RESUME_WOUT_CONVENTION": packet.wout_convention,
        "RESUME_WOUT_OFF_SPEC": packet.wout_off_spec,
    }


def build_checkpoint_seed_sidecar(
    packet: ResumePacket,
    *,
    checkpoint_iteration: int | None,
    runtime_fields: Mapping[str, object],
) -> dict[str, object]:
    """Contract-only seed metadata for one checkpoint or best-feasible folder.

    The output carries the packet's seed-loading fields, its file identities and
    run-true ``runtime_fields`` overlays. It never contains a path.
    """
    if not isinstance(packet, ResumePacket):
        raise ValueError("packet must be a ResumePacket")
    iteration = None
    if checkpoint_iteration is not None:
        iteration = _int_value("checkpoint_iteration", checkpoint_iteration, 0, 10**12)
    if not isinstance(runtime_fields, Mapping):
        raise ValueError("runtime_fields must be a mapping")
    sidecar: dict[str, object] = {
        "ARTIFACT_KIND": _CHECKPOINT_SEED_ARTIFACT_KIND,
        "CHECKPOINT_SEED_SCHEMA_VERSION": _CHECKPOINT_SEED_SCHEMA_VERSION,
        "CHECKPOINT_ITERATION": iteration,
        **resume_packet_results_fields(packet),
        "banana_surf_radius": float(packet.banana_surf_radius_m),
        "order": int(packet.order),
        "banana_init_current_A": float(packet.banana_init_current_A),
        "FLIP_BANANA": bool(packet.flip_banana),
        "COIL_GROUPS": packet.coil_groups.json_payload(),
        "NUM_TF_COILS": packet.coil_groups.tf[1],
        "NUM_BANANA_COILS": packet.coil_groups.banana[1],
        "NUM_PROXY_COILS": 0,
        "NUM_VF_COILS": 0,
        "FINITE_CURRENT_MODE": "vacuum",
        "BOOZER_CURRENT_CONVENTION": "mu0",
        "PROXY_PLASMA_CURRENT_A": 0.0,
        "VF_CURRENT_A": 0.0,
        "COIL_WINDING_SURFACE_MAJOR_RADIUS_M": float(packet.winding_major_radius_m),
        "COIL_WINDING_SURFACE_MINOR_RADIUS_M": float(packet.winding_minor_radius_m),
        "COIL_WINDING_SURFACE_R0_COEFFICIENT_M": float(packet.winding_r0_coefficient_m),
        "CC_THRESHOLD": packet.cc_threshold_m,
        "CURVATURE_THRESHOLD": packet.curvature_threshold_inv_m,
    }
    for key, value in runtime_fields.items():
        if key.startswith("RESUME_") or key in ("ARTIFACT_KIND", "CHECKPOINT_SEED_SCHEMA_VERSION"):
            raise ValueError(f"runtime_fields may not override packet provenance key {key!r}")
        if value is not None:
            sidecar[key] = value
    return sidecar
