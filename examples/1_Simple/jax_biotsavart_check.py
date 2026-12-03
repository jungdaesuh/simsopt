#!/usr/bin/env python
"""Compare JaxBiotSavart against native C++ BiotSavart on a stellarator coil set."""

import argparse
import numpy as np

from simsopt.field import BiotSavart, Current, JaxBiotSavart, coils_via_symmetries
from simsopt.geo import create_equally_spaced_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="Optional JAX device ('cpu', 'gpu', or None).")
    args = parser.parse_args()

    base_curves = create_equally_spaced_curves(4, 2, stellsym=True, R0=1.0, R1=0.45, order=3, numquadpoints=64)
    base_currents = [Current(1e5 * (1.0 + 0.1 * i)) for i in range(len(base_curves))]
    coils = coils_via_symmetries(base_curves, base_currents, 2, True)

    phi = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    points_cyl = np.column_stack((np.full_like(phi, 1.0), phi, 0.05 * np.sin(2.0 * phi)))

    native = BiotSavart(coils).set_points_cyl(points_cyl)
    jax_field = JaxBiotSavart(coils, device=args.device).set_points_cyl(points_cyl)

    for label, jax_val, native_val in (
        ("B", np.asarray(jax_field.B()), native.B()),
        ("AbsB", np.asarray(jax_field.AbsB()), native.AbsB()),
        ("B_cyl", np.asarray(jax_field.B_cyl()), native.B_cyl()),
    ):
        err = np.max(np.abs(jax_val - native_val))
        print(f"{label}: max abs diff = {err:.3e}")
        np.testing.assert_allclose(jax_val, native_val, rtol=1e-12, atol=1e-14)

    jax_derivs = jax_field.dB_by_dcoilcurrents()
    native_derivs = native.dB_by_dcoilcurrents()
    if len(jax_derivs) != len(native_derivs):
        raise ValueError(f"Expected {len(native_derivs)} coil derivatives, got {len(jax_derivs)}.")
    for j_db, n_db in zip(jax_derivs, native_derivs):
        np.testing.assert_allclose(np.asarray(j_db), n_db, rtol=1e-12, atol=1e-14)
    print(f"Verified parity across {len(coils)} coils and {len(phi)} evaluation points.")


if __name__ == "__main__":
    main()
