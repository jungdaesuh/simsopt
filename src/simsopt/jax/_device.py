"""Device resolution, float64 enforcement, safe host-to-device copies, and JIT wrapper."""

from __future__ import annotations

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np


def ensure_x64() -> None:
    """Enable 64-bit JAX floating-point precision without initializing XLA."""
    jax.config.update("jax_enable_x64", True)
    if not jax.config.values.get("jax_enable_x64"):
        raise RuntimeError(
            "JAX float64 precision (jax_enable_x64=True) could not be enabled."
        )


def _device_context(reference):
    """Keep constant-folded empty outputs on ``reference``'s concrete device."""
    if isinstance(reference, jax.Device):
        return jax.default_device(reference)
    if isinstance(reference, jax.Array) and not isinstance(reference, jax.core.Tracer):
        device = getattr(reference, "device", None)
        if isinstance(device, jax.Device):
            return jax.default_device(device)
        devices = reference.devices()
        if len(devices) == 1:
            return jax.default_device(next(iter(devices)))
    return contextlib.nullcontext()


def resolve_device(device=None) -> jax.Device | None:
    """Resolve ``None``, ``'cpu'``, ``'gpu'``, ``'cuda'``, or a ``jax.Device``.

    Args:
        device (str | jax.Device | None): Backend name (``'cpu'``, ``'gpu'``,
            ``'cuda'``), concrete ``jax.Device``, or ``None`` for JAX default.

    Returns:
        jax.Device | None: Resolved device handle, or ``None`` if unconstrained.
    """
    if device is None or isinstance(device, jax.Device):
        return device
    if isinstance(device, str):
        backend = device.lower()
        if backend not in ("cpu", "gpu", "cuda"):
            raise ValueError(
                f"Unknown device {device!r}; expected None, 'cpu', 'gpu', 'cuda', or jax.Device."
            )
        try:
            devices = jax.devices(backend)
        except RuntimeError as exc:
            raise RuntimeError(f"JAX backend {device!r} is unavailable.") from exc
        if not devices:
            raise RuntimeError(f"No JAX devices available for backend {device!r}.")
        return devices[0]
    raise ValueError(
        f"Invalid device {device!r}; expected None, 'cpu', 'gpu', 'cuda', or jax.Device."
    )


def _to_device(value, *, np_dtype, jax_dtype, device=None, copy_array: bool = False) -> jax.Array:
    resolved = resolve_device(device)
    if isinstance(value, jax.core.Tracer):
        return value if value.dtype == jax_dtype else jnp.asarray(value, dtype=jax_dtype)
    if isinstance(value, jax.Array):
        arr = (
            jnp.array(value, dtype=jax_dtype, copy=True)
            if copy_array
            else jnp.asarray(value, dtype=jax_dtype)
        )
        if resolved is not None and arr.device != resolved:
            arr = jax.device_put(arr, device=resolved)
        return arr
    if isinstance(value, (list, tuple)) and any(isinstance(x, jax.Array) for x in jax.tree.leaves(value)):
        arr = jnp.asarray(value, dtype=jax_dtype)
        if resolved is not None and not isinstance(arr, jax.core.Tracer) and arr.device != resolved:
            arr = jax.device_put(arr, device=resolved)
        return arr
    # Copy host buffers synchronously so later caller writes cannot race async JAX reads.
    copied = np.array(value, dtype=np_dtype, copy=True)
    return jax.device_put(copied, device=resolved) if resolved is not None else jnp.asarray(copied, dtype=jax_dtype)


def to_device_f64(value, device=None, *, copy_array: bool = False) -> jax.Array:
    """Enable float64 and place ``value`` as a float64 ``jax.Array`` safely.

    Args:
        value (array-like): Input array, scalar, sequence, JAX array, or tracer.
        device (str | jax.Device | None): Optional target JAX placement.
        copy_array (bool): Copy existing ``jax.Array`` buffers before placement.

    Returns:
        jax.Array: Float64 JAX array (or tracer) placed on ``device``.
    """
    ensure_x64()
    return _to_device(value, np_dtype=np.float64, jax_dtype=jnp.float64, device=device, copy_array=copy_array)


_INT32_INFO = np.iinfo(np.int32)


def to_device_i32(value, device=None, *, copy_array: bool = False) -> jax.Array:
    """Place ``value`` as an int32 ``jax.Array`` without float conversion.

    Args:
        value (array-like): Integer indices, array, JAX array, or tracer.
        device (str | jax.Device | None): Optional target JAX placement.
        copy_array (bool): Copy existing ``jax.Array`` buffers before placement.

    Returns:
        jax.Array: Int32 JAX array (or tracer) placed on ``device``.
    """
    if not isinstance(value, (jax.Array, jax.core.Tracer)):
        host = np.asarray(value)
        if host.size > 0 and (
            int(np.min(host)) < _INT32_INFO.min or int(np.max(host)) > _INT32_INFO.max
        ):
            raise OverflowError(
                f"Index value outside signed int32 range [{_INT32_INFO.min}, {_INT32_INFO.max}]."
            )
    return _to_device(value, np_dtype=np.int32, jax_dtype=jnp.int32, device=device, copy_array=copy_array)


def to_device_bool(value, device=None, *, copy_array: bool = False) -> jax.Array:
    """Place ``value`` as a boolean ``jax.Array`` without float conversion.

    Args:
        value (array-like): Boolean masks, array, JAX array, or tracer.
        device (str | jax.Device | None): Optional target JAX placement.
        copy_array (bool): Copy existing ``jax.Array`` buffers before placement.

    Returns:
        jax.Array: Boolean JAX array (or tracer) placed on ``device``.
    """
    return _to_device(value, np_dtype=np.bool_, jax_dtype=jnp.bool_, device=device, copy_array=copy_array)


def _copy_numpy_leaves(arg):
    """Snapshot NumPy leaves before async dispatch, including registered PyTrees."""
    if type(arg) in (int, float, bool, str, bytes, type(None)) or isinstance(arg, jax.Array):
        return arg
    if isinstance(arg, np.ndarray):
        return np.array(arg, copy=True)
    leaves, treedef = jax.tree_util.tree_flatten(arg)
    if not any(isinstance(leaf, np.ndarray) for leaf in leaves):
        return arg
    return jax.tree_util.tree_unflatten(
        treedef,
        [np.array(leaf, copy=True) if isinstance(leaf, np.ndarray) else leaf for leaf in leaves],
    )


def jit(fun, **kwargs):
    """Wrap ``jax.jit`` and snapshot NumPy arguments before asynchronous dispatch.

    Kept local to ``simsopt.jax`` rather than importing ``simsopt.geo.jit`` so
    standalone ``simsopt.jax`` imports do not trigger ``geo.jit``'s CPU
    platform lock, and to expose ``.lower`` for StableHLO inspection.

    Args:
        fun (Callable): Pure Python function to compile with ``jax.jit``.
        **kwargs: Keyword arguments forwarded to ``jax.jit``.

    Returns:
        Callable: Compiled callable copying NumPy leaves prior to execution.
    """
    compiled = jax.jit(fun, **kwargs)

    @functools.wraps(fun)
    def wrapped(*args, **kw):
        safe_args = tuple(_copy_numpy_leaves(a) for a in args)
        safe_kw = {k: _copy_numpy_leaves(v) for k, v in kw.items()} if kw else kw
        return compiled(*safe_args, **safe_kw)

    wrapped.lower = compiled.lower
    return wrapped
