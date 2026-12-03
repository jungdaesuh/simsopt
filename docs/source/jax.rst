``simsopt.jax`` Subpackage
==========================

``simsopt.jax`` is an opt-in subpackage built into ``simsopt`` providing
JAX-accelerated ``float64`` Biot-Savart magnetic field evaluation on CPU and
GPU. Core ``simsopt`` and its C++ ``simsopt.field.BiotSavart`` implementation
remain the default.

Usage
-----

``simsopt.jax`` ships inside ``simsopt`` with no separate package installation.
:class:`~simsopt.jax.biotsavart.JaxBiotSavart` is also re-exported from
``simsopt.field`` alongside :class:`~simsopt.field.biotsavart.BiotSavart`:

.. code-block:: python

    from simsopt.field import JaxBiotSavart

Device Placement and Determinism
--------------------------------

- **CPU JAX is for CI and testing only.** Native C++ ``simsopt.field.BiotSavart``
  is faster on CPU than JAX CPU execution.
- **GPU execution** can be selected via ``JaxBiotSavart(coils, device="gpu")``
  or ``JAX_PLATFORMS=cuda``. For reproducible bitwise GPU results across runs,
  set ``XLA_FLAGS`` before JAX initializes its backend:

  .. code-block:: bash

      export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops=true"

- Importing ``simsopt.jax`` (or ``simsopt.geo`` / ``simsopt.field``) enables
  64-bit JAX precision (``jax_enable_x64=True``). Importing bare ``simsopt``
  alone leaves JAX configuration untouched.

MJX-Style PyTree Coil Boundary
------------------------------

For end-to-end ``jax.jit``, ``jax.value_and_grad``, and ``jax.vmap`` loops
without host-to-device round-trips, convert a SIMSOPT coil graph once with
:func:`simsopt.jax.coils.put_coils`. The PyTree coil boundary lives in the
explicit ``simsopt.jax.coils`` submodule and is deliberately not re-exported
from ``simsopt.jax``: a bare ``import simsopt.jax`` still loads ``simsoptpp``
through ``simsopt._core``, but it does not import ``simsopt.geo`` or
``simsopt.field`` and therefore does not trigger the default CPU platform lock
in ``simsopt.geo.jit``. Import ``simsopt.jax.coils`` explicitly when the coil
boundary is needed:

.. code-block:: python

    import jax
    from simsopt.jax.coils import biot_savart_B_coils, get_coils, put_coils

    model, params = put_coils(coils, device="gpu")

    @jax.jit
    def objective(p):
        B = biot_savart_B_coils(surface_points, model, p)
        return jax.numpy.mean(jax.numpy.sum(B**2, axis=-1))

    val, grad = jax.value_and_grad(objective)(params)
    # ... optimize params ...
    get_coils(model, params, coils)

Call :func:`simsopt.jax.coils.put_coils` again whenever quadrature nodes, fixed/free
DOF masks, fixed DOF values, ``ScaledCurrent.scale``, or ``RotatedCurve``
rotations change on the host ``coils``. :func:`simsopt.jax.coils.get_coils` validates
the target coil graph's layout and free-DOF masks before writing ``params.free_dofs``
back.

Feature Parity Table
--------------------

.. list-table::
   :header-rows: 1

   * - Feature
     - ``simsopt.field.BiotSavart`` (C++)
     - ``simsopt.field.JaxBiotSavart``
     - ``simsopt.jax.coils.put_coils`` (PyTree)
   * - ``B``, ``AbsB``, ``GradAbsB``, ``B_cyl``, ``A_cyl``, ``GradAbsB_cyl``
     - Yes
     - Yes
     - Pure ``biot_savart_*`` + ``biot_savart_B_coils``
   * - ``dB_by_dcoilcurrents``, ``d2B_by_dXdcoilcurrents``, ``d3B_by_dXdXdcoilcurrents``
     - Yes
     - Yes
     - Differentiate ``params`` via JAX autodiff (shared free parameters)
   * - ``dA_by_dcoilcurrents``, ``d2A_by_dXdcoilcurrents``, ``d3A_by_dXdXdcoilcurrents``
     - Yes
     - Yes
     - Differentiate ``params`` via JAX autodiff (shared free parameters)
   * - ``dB_by_dX``, ``d2B_by_dXdX``, ``B_vjp``, ``B_and_dB_vjp``
     - Yes
     - Yes
     - Pure kernels + ``jax.grad`` / ``jax.vjp``
   * - ``B_and_dB``
     - Separate ``B()`` and ``dB_by_dX()``
     - Yes
     - Pure kernels + ``jax.grad`` / ``jax.vjp``
   * - ``A``, ``dA_by_dX``, ``d2A_by_dXdX``, ``A_vjp``, ``A_and_dA_vjp``
     - Yes
     - Yes
     - Pure kernels + ``jax.grad`` / ``jax.vjp``
   * - Supported curves
     - All ``Curve`` classes
     - All ``Curve`` classes
     - ``CurveXYZFourier``, ``JaxCurveXYZFourier``, ``RotatedCurve`` (others raise ``NotImplementedError``)
   * - Supported currents
     - All ``CurrentBase`` classes
     - All ``CurrentBase`` classes
     - ``Current``, ``ScaledCurrent``, ``CurrentSum``
   * - Field arithmetic (``+``, ``*``), tracing, ``InterpolatedField``
     - Yes
     - Not supported (raises ``TypeError``)
     - Use pure JAX functions directly

Differentiating :class:`simsopt.jax.coils.CoilParams` through JAX autodiff
produces sensitivities with respect to the shared free parameters packed in
``params.free_dofs``, matching native
:obj:`simsopt._core.derivative.Derivative`. When several coils share a
current (through ``ScaledCurrent`` or ``CurrentSum``, for example), the result
is a sensitivity with respect to that shared parameter, not independent
per-coil current sensitivities.

Note that :func:`simsopt.jax.coils.get_coils` validates the target coil graph
positionally: curve/current types, sharing topology, Fourier orders,
quadrature points, composed ``RotatedCurve`` rotations, current weights, and
free-DOF masks must all match the model, regardless of when the target objects
were created.
