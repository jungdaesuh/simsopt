"""Opt-in JAX-accelerated Biot-Savart magnetic field subpackage for simsopt."""

from ._device import ensure_x64, resolve_device
from .biotsavart import (
    JaxBiotSavart,
    biot_savart_A,
    biot_savart_B,
    biot_savart_B_and_dB,
    biot_savart_B_and_dB_vjp,
    biot_savart_B_vjp,
    biot_savart_d2A_by_dXdX,
    biot_savart_d2B_by_dXdX,
    biot_savart_dA_by_dX,
    biot_savart_dB_by_dX,
    group_coil_data,
    hessian_point_chunk_size,
)

__all__ = [
    "JaxBiotSavart",
    "biot_savart_A",
    "biot_savart_B",
    "biot_savart_B_and_dB",
    "biot_savart_B_and_dB_vjp",
    "biot_savart_B_vjp",
    "biot_savart_d2A_by_dXdX",
    "biot_savart_d2B_by_dXdX",
    "biot_savart_dA_by_dX",
    "biot_savart_dB_by_dX",
    "ensure_x64",
    "group_coil_data",
    "hessian_point_chunk_size",
    "resolve_device",
]

ensure_x64()
