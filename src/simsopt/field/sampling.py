import numpy as np


def draw_uniform_on_curve(curve, nsamples, safetyfactor=10, randomgen=None):
    r"""
    Uses rejection sampling to sample points on a curve. *Warning*: assumes that
    the underlying quadrature points on the Curve are uniformly distributed.

    Args:
        curve: The :mod:`simsopt.geo.curve.Curve` to spawn the particles on.
        nsamples: number of samples.
        safetyfactor (float): Positive proposal multiplier. The sampler tries
                              ``int(safetyfactor * nsamples)`` proposals.
        randomgen: a :obj:`numpy.random.Generator` or
                   :obj:`numpy.random.RandomState` to draw from. Defaults to
                   the global ``np.random``.

    Raises:
        ValueError: If ``safetyfactor`` is not positive.
        AssertionError: If fewer than ``nsamples`` proposals are accepted.
    """
    if not safetyfactor > 0:
        raise ValueError("safetyfactor must be positive")
    nattempts = int(safetyfactor * nsamples)
    alen = curve.incremental_arclength()
    M = np.max(alen)
    rng = np.random if randomgen is None else randomgen
    draw_int = rng.integers if hasattr(rng, "integers") else rng.randint
    idxs = draw_int(0, alen.shape[0], size=(nattempts, ))
    accept = np.where(rng.uniform(low=0, high=1, size=(nattempts, )) < alen[idxs]/M)[0]
    assert len(accept) >= nsamples
    idxs = np.sort(idxs[accept[:nsamples]])
    xyz = curve.gamma()[idxs, :]
    return xyz, idxs


def draw_uniform_on_surface(surface, nsamples, safetyfactor=10, randomgen=None):
    r"""
    Uses rejection sampling to sample points on a surface. *Warning*: assumes that
    the underlying quadrature points on the surface are uniformly distributed.

    Args:
        surface: The :mod:`simsopt.geo.surface.Surface` to spawn the particles
                 on.
        nsamples: number of samples.
        safetyfactor (float): Positive proposal multiplier. The sampler tries
                              ``int(safetyfactor * nsamples)`` proposals.
        randomgen: a :obj:`numpy.random.Generator` or
                   :obj:`numpy.random.RandomState` to draw from. Defaults to
                   the global ``np.random``.

    Raises:
        ValueError: If ``safetyfactor`` is not positive.
        AssertionError: If fewer than ``nsamples`` proposals are accepted.
    """
    if not safetyfactor > 0:
        raise ValueError("safetyfactor must be positive")
    nattempts = int(safetyfactor * nsamples)
    jac = np.linalg.norm(surface.normal().reshape((-1, 3)), axis=1)
    M = np.max(jac)
    rng = np.random if randomgen is None else randomgen
    draw_int = rng.integers if hasattr(rng, "integers") else rng.randint
    idxs = draw_int(0, jac.shape[0], size=(nattempts, ))
    accept = np.where(rng.uniform(low=0, high=1, size=(nattempts, )) < jac[idxs]/M)[0]
    assert len(accept) >= nsamples
    idxs = np.sort(idxs[accept[:nsamples]])
    gamma = surface.gamma()
    order = 'F' if np.isfortran(gamma) else 'C'
    idxs = np.unravel_index(idxs, gamma.shape[:2], order)
    xyz = gamma[idxs[0], idxs[1], :]
    return xyz, idxs
