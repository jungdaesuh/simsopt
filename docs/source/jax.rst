``simsopt.jax`` Subpackage
==========================

``simsopt.jax`` is an opt-in subpackage built into ``simsopt`` providing
JAX-accelerated ``float64`` Biot-Savart magnetic field evaluation on CPU and
GPU. Core ``simsopt`` and its C++ ``simsopt.field.BiotSavart`` implementation
remain the default.

Usage
-----

``simsopt.jax`` ships inside ``simsopt`` with no separate package installation
(requires JAX ``>=0.4.31``). :class:`~simsopt.jax.biotsavart.JaxBiotSavart` is
also re-exported from ``simsopt.field`` alongside
:class:`~simsopt.field.biotsavart.BiotSavart`:

.. code-block:: python

    from simsopt.field import JaxBiotSavart

Device Placement and Determinism
--------------------------------

- **CPU JAX is for CI and testing only.** Native C++ ``simsopt.field.BiotSavart``
  is faster on CPU than JAX CPU execution.
- **GPU execution** for :class:`~simsopt.jax.biotsavart.JaxBiotSavart` is
  selected via ``JaxBiotSavart(coils, device="gpu")``. Because
  ``simsopt.geo.jit`` sets ``jax_platform_name="cpu"`` on import, keep CPU
  enabled in ``JAX_PLATFORMS`` (or leave ``JAX_PLATFORMS`` unset) when importing
  ``simsopt.field``; setting ``JAX_PLATFORMS=cuda`` alone applies only to
  standalone ``import simsopt.jax`` array kernels. For reproducible bitwise GPU
  results across runs, set ``XLA_FLAGS`` before JAX initializes its backend:

  .. code-block:: bash

      export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops=true"

- Importing ``simsopt.jax`` (or ``simsopt.geo`` / ``simsopt.field``) enables
  64-bit JAX precision (``jax_enable_x64=True``). Importing bare ``simsopt``
  alone leaves JAX configuration untouched.

Feature Parity Table
--------------------

.. list-table::
   :header-rows: 1

   * - Feature
     - ``simsopt.field.BiotSavart`` (C++)
     - ``simsopt.field.JaxBiotSavart``
   * - ``B``, ``AbsB``, ``GradAbsB``, ``B_cyl``, ``A_cyl``, ``GradAbsB_cyl``
     - Yes
     - Yes
   * - ``dB_by_dcoilcurrents``, ``d2B_by_dXdcoilcurrents``, ``d3B_by_dXdXdcoilcurrents``
     - Yes
     - Yes
   * - ``dA_by_dcoilcurrents``, ``d2A_by_dXdcoilcurrents``, ``d3A_by_dXdXdcoilcurrents``
     - Yes
     - Yes
   * - ``dB_by_dX``, ``d2B_by_dXdX``, ``B_vjp``, ``B_and_dB_vjp``
     - Yes
     - Yes
   * - ``B_and_dB``
     - Separate ``B()`` and ``dB_by_dX()``
     - Yes
   * - ``A``, ``dA_by_dX``, ``d2A_by_dXdX``, ``A_vjp``, ``A_and_dA_vjp``
     - Yes
     - Yes
   * - Field arithmetic (``+``, ``*``), tracing, ``InterpolatedField``
     - Yes
     - Not supported (raises ``TypeError``)
