from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Final, NamedTuple

import numpy as np
from numpy.linalg import LinAlgError
from scipy import constants
from scipy.linalg import lu
from scipy.optimize import minimize, least_squares
import simsoptpp as sopp

from .surfaceobjectives import boozer_surface_residual, boozer_surface_dexactresidual_dcoils_dcurrents_vjp, boozer_surface_dlsqgrad_dcoils_vjp
from .._core.optimizable import Optimizable
from ..objectives.utilities import forward_solve
from functools import partial

__all__ = ['BoozerSurface']


def _boozer_newton_solve_persists(success, final_norm, initial_norm):
    """Decide whether a Newton-type iterate may replace the starting surface.

    The next solve starts from whatever surface, iota and G this solve leaves
    behind. A converged iterate is kept. A non-converged iterate is kept only if
    its convergence norm is finite and no larger than the starting norm, so a
    loosely converged step still advances the start point while a blow-up does
    not.

    Args:
        success (bool): Whether the solver met its tolerance.
        final_norm (float): Convergence norm at the final iterate.
        initial_norm (float): Convergence norm at the starting point.

    Returns:
        bool: True if the final iterate should be written to the surface.
    """
    return bool(success or (np.isfinite(final_norm) and final_norm <= initial_norm))


def _check_iota_collapse_arguments(iota_collapse_fraction, iota_reference):
    """Raise ValueError unless the iota-collapse guard arguments are valid.

    Args:
        iota_collapse_fraction: None, or a finite real number in (0, 1).
        iota_reference: None, or a finite nonzero real number.
    """
    if iota_collapse_fraction is not None and (
            isinstance(iota_collapse_fraction, bool) or not isinstance(iota_collapse_fraction, Real)
            or not 0. < iota_collapse_fraction < 1.):
        raise ValueError(f"iota_collapse_fraction must be None or a float in (0, 1), got {iota_collapse_fraction!r}")
    if iota_reference is not None and (
            isinstance(iota_reference, bool) or not isinstance(iota_reference, Real)
            or not np.isfinite(iota_reference) or iota_reference == 0):
        raise ValueError(f"iota_reference must be None or a finite nonzero float, got {iota_reference!r}")


# Why a Chord-Newton warm start fell back to BFGS. "no_cached_plu": no stored factorization
# fits the problem (always the case on a cold start); the others are returned by the
# Chord-Newton solver itself.
CHORD_NEWTON_ABORT_REASONS: Final[tuple[str, ...]] = (
    "no_cached_plu", "invalid_plu", "plu_shape_mismatch", "iota_floor", "nonfinite_start",
    "lu_solve_error", "nonfinite_dx", "not_descent", "backtrack_exhausted", "nonfinite_trial",
    "stall_pre_refresh", "stall_post_refresh", "iter_limit")


@dataclass(frozen=True)
class ChordNewtonStats:
    """
    Counts of the BoozerLS solves that were eligible for the Chord-Newton warm start: those
    with ``chord_newton_warmstart`` on and ``bfgs_maxiter > 0`` that actually ran a solve.
    Every such solve is either a hit or a fallback to BFGS with exactly one reason, so
    ``lbfgs_fallbacks == sum(abort_reasons.values())``.

    Attributes:
        chord_hits: solves where the Chord-Newton warm start converged and replaced BFGS.
        lbfgs_fallbacks: solves that fell back to BFGS.
        abort_reasons: fallbacks per reason, with every key of ``CHORD_NEWTON_ABORT_REASONS``.
    """
    chord_hits: int
    lbfgs_fallbacks: int
    abort_reasons: Mapping[str, int]


class _ChordFactor(NamedTuple):
    """A Hessian LU factorization kept for the Chord-Newton warm start.

    Attributes:
        key: compatibility key of the problem it belongs to; see ``BoozerSurface._chord_cache_key``.
        x: solution ``[surface dofs, iota(, G)]`` at which the Hessian was factorized.
        coil_dofs: the full coil dof vector of that solve.
        PLU: the factors ``(P, L, U)``.
    """
    key: tuple
    x: np.ndarray
    coil_dofs: np.ndarray
    PLU: tuple


# Most factorizations kept for the Chord-Newton warm start.
_CHORD_CACHE_SIZE = 4


def _relative_coil_distance(c_a, c_b):
    """Distance between two coil dof vectors, each component scaled by max(|c_a|, |c_b|, 1)."""
    scale = np.maximum(np.maximum(np.abs(c_a), np.abs(c_b)), 1.)
    return float(np.linalg.norm((c_a - c_b) / scale))


class BoozerSurface(Optimizable):
    r"""
    The BoozerSurface class computes a flux surface of a BiotSavart magnetic field where the angles
    of the surface are Boozer angles [1,2]. The class takes as input a Surface representation 
    (:obj:`~simsopt.geo.SurfaceXYZFourier` or :obj:`~simsopt.geo.SurfaceXYZTensorFourier`), 
    a BiotSavart magnetic field, a flux surface label evaluator, and a target value of the label.

    The Boozer angles are computed by solving a constrained least squares problem,

        .. math::

            \min_x J(x) = \frac{1}{2} \mathbf r^T(x) \mathbf r(x)

    subject to

        .. math::
            
            l(x) = l_0

            z(\varphi=0,\theta=0) = 0

    where :math:`\mathbf r` is a vector of residuals computed by :obj:`~simsopt.geo.boozer_surface_residual`, 
    :math:`l` is a surface label function with target value :math:`l_0`. The degrees of freedom are the
    surface coefficients, the rotational transform, :math:`\iota`, and the value of Boozer's :math:`G` on the surface.
    This objective is zero when the surface corresponds to a magnetic surface of the field, :math:`(\phi,\theta)` 
    that parametrize the surface correspond to Boozer angles, and the constraints are satisfied.

    The recommended approach to finding the Boozer angles is to use the :mod:`run_code` method,
        
        :obj:`~simsopt.geo.BoozerSurface.run_code(iota_guess, G=G_guess)`.
    
    Depending on how the class is initialized, :mod:`run_code`, will use either the BoozerLS [2] or BoozerExact [1] approach
    to finding the flux surface. The BoozerLS approach finds the flux surface by solving the constrained least squares
    problem mentioned above. The methods

        #. :obj:`~simsopt.geo.BoozerSurface.minimize_boozer_penalty_constraints_LBFGS`
        #. :obj:`~simsopt.geo.BoozerSurface.minimize_boozer_penalty_constraints_newton`
        #. :obj:`~simsopt.geo.BoozerSurface.minimize_boozer_penalty_constraints_ls`

    scalarize the constrained problem using a quadratic penalty method, 
    and apply L-BFGS, Newton, or :mod:`scipy.optimize.least_squares` to solve the penalty problem.
    Alternatively, the constraints can be enforced exactly (not with a penalty) using,

        :obj:`~simsopt.geo.BoozerSurface.minimize_boozer_exact_constraints_newton`

    In this approach, Newton's method is used to solve the first order necessary conditions for optimality. Note
    that this differs from the BoozerExact approach.The BoozerExact approach solves the residual equations directly
    at a specific set of colocation points on the surface,

        .. math::

            \mathbf r(x) = 0

            l(x) = l_0

            z(\varphi=0,\theta=0) = 0

    The colocation points are chosen such that the number of colocation points is equal to the number of unknowns
    in on the surface, so that the resulting nonlinear system of equations can be solved using
    Newton's method. The BoozerExact approach is implemented in
        
         :obj:`~simsopt.geo.BoozerSurface.solve_residual_equation_exactly_newton`
    
    Generally, the BoozerExact approach is faster than the BoozerLS approach, but it is less robust. Note that there 
    are specific requirements on the set of colocation points, i.e. :mod:`surface.quadpoints_phi` and 
    :mod:`surface.quadpoints_theta`, for stellarator symmetric BoozerExact surfaces. See the class method 
    :obj:`~simsopt.geo.BoozerSurface.solve_residual_equation_exactly_newton` and :obj:`~simsopt.geo.SurfaceXYZTensorFourier.get_stellsym_mask()`
    for more information.

    *[1]: Giuliani A, Wechsung F, Stadler G, Cerfon A, Landreman M. Direct computation of magnetic surfaces in Boozer coordinates and coil optimization for quasisymmetry. Journal of Plasma Physics. 2022;88(4):905880401. doi:10.1017/S0022377822000563*
    
    *[2]: Giuliani, A., Wechsung, F., Cerfon, A., Landreman, M., & Stadler, G. (2023). Direct stellarator coil optimization for nested magnetic surfaces with precise quasi-symmetry. Physics of Plasmas, 30(4).*
    """

    def __init__(self, biotsavart, surface, label, targetlabel, constraint_weight=None, options=None):
        """
        Args:
            biotsavart (:obj:`~simsopt.field.BiotSavart`): BiotSavart object.
            surface (:obj:`~simsopt.geo.SurfaceXYZFourier`, :obj:`~simsopt.geo.SurfaceXYZTensorFourier`): Surface object.
            label (:obj:`~simsopt._core.optimizable.Optimizable`): A method that computes a flux surface label for the surface, such as  
                :obj:`~simsopt.geo.Volume`, :obj:`~simsopt.geo.Area`, or :obj:`~simsopt.geo.ToroidalFlux`.
            targetlabel (float): The target value of the label on the surface.
            constraint_weight (float, Optional): The weight of the label constraint used when solving Boozer least squares. 
                If None, then Boozer Exact is used in the :mod:`run_code` method.
            options (dict, Optional): A dictionary of solver options. If a keyword is not specified, then a default
                value is used. Possible keywords are:

                - `verbose` (bool): display convergence information. Defaults to True.
                - `newton_tol` (float): tolerance for newton solver. Defaults to 1e-13 for BoozerExact and 1e-11 for BoozerLS.
                - `bfgs_tol` (float): tolerance for bfgs solver. Defaults to 1e-10.
                - `newton_maxiter` (int): maximum number of iterations for Newton solver. Defaults to 40.
                - `bfgs_maxiter` (int): maximum number of iterations for BFGS solver. Defaults to 1500.
                - `limited_memory` (bool): True if L-BFGS solver is desired, False if the BFGS solver otherwise. Defaults to False.
                - `weight_inv_modB` (float): for BoozerLS surfaces, weight the residual by modB so that it does not scale with coil currents.  Defaults to True.
                - `chord_newton_warmstart` (bool): for BoozerLS surfaces, first try a Chord-Newton solve that reuses the
                  Hessian LU factorization of an earlier converged solve, and fall back to BFGS if it does not converge.
                  The Newton polish runs in both cases. Defaults to False.
        """
        super().__init__(depends_on=[biotsavart])

        from simsopt.geo import SurfaceXYZFourier, SurfaceXYZTensorFourier
        if not isinstance(surface, SurfaceXYZTensorFourier) and not isinstance(surface, SurfaceXYZFourier):
            raise Exception("The input surface must be a SurfaceXYZTensorFourier or SurfaceXYZFourier.")

        self.biotsavart = biotsavart
        self.surface = surface
        self.label = label
        self.targetlabel = targetlabel
        self.constraint_weight = constraint_weight
        self.boozer_type = 'ls' if constraint_weight else 'exact'
        self.need_to_run_code = True
        self.res = None
        self._chord_cache = []
        self._chord_hits = 0
        self._chord_fallbacks = 0
        self._chord_abort_counts = dict.fromkeys(CHORD_NEWTON_ABORT_REASONS, 0)

        if options is None:
            options = {}

        # set the default options now
        if 'verbose' not in options:
            options['verbose'] = True

        # default solver options for the BoozerExact and BoozerLS solvers
        if self.boozer_type == 'exact':
            if 'newton_tol' not in options:
                options['newton_tol'] = 1e-13
            if 'newton_maxiter' not in options:
                options['newton_maxiter'] = 40
        elif self.boozer_type == 'ls':
            if 'bfgs_tol' not in options:
                options['bfgs_tol'] = 1e-10
            if 'newton_tol' not in options:
                options['newton_tol'] = 1e-11
            if 'newton_maxiter' not in options:
                options['newton_maxiter'] = 40
            if 'bfgs_maxiter' not in options:
                options['bfgs_maxiter'] = 1500
            if 'limited_memory' not in options:
                options['limited_memory'] = False
            if 'weight_inv_modB' not in options:
                options['weight_inv_modB'] = True
            if 'chord_newton_warmstart' not in options:
                options['chord_newton_warmstart'] = False
            elif not isinstance(options['chord_newton_warmstart'], bool):
                raise ValueError(f"chord_newton_warmstart must be a bool, got {options['chord_newton_warmstart']!r}")
        self.options = options

    def recompute_bell(self, parent=None):
        self.need_to_run_code = True

    def _invalidate_children(self):
        for weakref_child in self._children:
            child = weakref_child()
            if child is not None:
                child.set_recompute_flag(parent=self)

    @property
    def chord_newton_stats(self):
        """
        ChordNewtonStats: snapshot of the Chord-Newton warm-start counters since construction.
        The counters are never reset; compare two snapshots to count the solves in between.
        """
        return ChordNewtonStats(self._chord_hits, self._chord_fallbacks,
                                MappingProxyType(dict(self._chord_abort_counts)))

    def run_code_from_last_solution(self):
        """
        Re-solve from the iota and G of the last solve if the coils changed since then.

        Returns:
            dict: the current solve result, ``self.res``.
        """
        if self.res is None:
            raise RuntimeError("BoozerSurface has no solution yet; call run_code(iota, G) first.")
        if self.need_to_run_code:
            return self.run_code(self.res['iota'], G=self.res['G'])
        return self.res

    def run_code(self, iota, G=None, *, iota_collapse_fraction=None, iota_reference=None):
        """
        Run the default solvers, i.e., run Newton's method directly if you are computing a BoozerExact surface,
        and run BFGS followed by Newton if you are computing a BoozerLS surface.

        Args:
            iota (float): Guess for value of rotational transform on the surface.
            G (float, Optional): Guess for value of G on surface, defaults to None. Note that if None is used, then the coil currents must be fixed.
            iota_collapse_fraction (float, Optional): BoozerLS only. If set, the BFGS solve stops and fails as soon as
                ``|iota|`` drops below ``iota_collapse_fraction * |iota_reference|``, and the Newton polish is skipped.
                A collapse of iota toward zero means the solve is drifting to the magnetic axis rather than to a
                nearby flux surface. Defaults to None (no guard).
            iota_reference (float, Optional): Reference value for the guard. Defaults to None, which uses ``iota``.
        
        Returns:
            dict: A dictionary containing the results of the optimization. The dictionary contains the following keys in addition
            to others:

                - `"residual"`: the residual of the optimization problem
                - `"iter"`: the number of iterations taken to converge
                - `"success"`: True if the optimization converged, False otherwise
                - `"G"`: the value of G on the surface
                - `"s"`: the surface object
                - `"iota"`: the value of iota on the surface
                - `"PLU"`: the LU decomposition of the hessian

        """
        _check_iota_collapse_arguments(iota_collapse_fraction, iota_reference)
        if not self.need_to_run_code:
            return

        # for coil optimizations, the gradient calculations of the objective assume that the coil currents are fixed when G is None.
        if G is None:
            assert np.all([c.current.dofs.all_fixed() for c in self.biotsavart.coils])

        # BoozerExact default solver
        if self.boozer_type == 'exact':
            res = self.solve_residual_equation_exactly_newton(iota=iota, G=G, tol=self.options['newton_tol'], maxiter=self.options['newton_maxiter'], verbose=self.options['verbose'])
            return res

        # BoozerLS default solver
        elif self.boozer_type == 'ls':
            # you need a label constraint for a BoozerLS surface
            assert self.constraint_weight is not None

            if iota_reference is None:
                iota_reference = iota
            res = self._run_boozer_ls(iota, G, iota_collapse_fraction, iota_reference)
            if not res['success']:
                # A rejected solve at these coils says nothing good about factors filed under them.
                self._forget_chord_plu(np.asarray(self.biotsavart.full_x, dtype=float))
            return res

    def _run_boozer_ls(self, iota, G, iota_collapse_fraction, iota_reference):
        """BoozerLS default solver: Chord-Newton warm start (opt-in) or BFGS, then the Newton polish."""
        # Opt-in warm start: Chord-Newton with a Hessian factorization from an earlier
        # converged solve of the same problem, which stays a good preconditioner while
        # the coils move little.
        used_chord = False
        chord_enabled = self.options['chord_newton_warmstart'] and self.options['bfgs_maxiter'] > 0
        PLU = None
        if self.res is None:
            # A cold start begins a new series of solves; earlier factors do not carry over.
            self._chord_cache = []
        elif chord_enabled:
            key = self._chord_cache_key(optimize_G=G is not None, weight_inv_modB=self.options['weight_inv_modB'],
                                        constraint_weight=self.constraint_weight)
            x_start = np.concatenate((self.surface.get_dofs(), [iota] if G is None else [iota, G]))
            PLU = self._lookup_chord_plu(key, x_start)
        if chord_enabled and PLU is None and self.options['verbose']:
            print(f"CHORD-NEWTON warm-start - False  reason=no_cached_plu, iter=0, "
                  f"iota={float(iota):.16f}, ||grad||_2 = {np.nan:.3e}, refreshes=0", flush=True)
        reason = 'no_cached_plu'
        if PLU is not None:
            bfgs_maxiter = int(self.options['bfgs_maxiter'])
            used_chord, x_chord, reason = self._minimize_boozer_penalty_constraints_chord_newton(
                tol=min(self.options['bfgs_tol'], self.options['newton_tol'] * 1e-2),
                accept_tol=self.options['bfgs_tol'], maxiter=min(30, bfgs_maxiter), max_total_iters=bfgs_maxiter,
                constraint_weight=self.constraint_weight, iota=iota, G=G, PLU=PLU,
                weight_inv_modB=self.options['weight_inv_modB'], verbose=self.options['verbose'],
                iota_collapse_fraction=iota_collapse_fraction, iota_reference=iota_reference)
            if used_chord:
                iota = float(x_chord[-2] if G is not None else x_chord[-1])
                if G is not None:
                    G = float(x_chord[-1])
        if chord_enabled:
            if used_chord:
                self._chord_hits += 1
            else:
                self._chord_fallbacks += 1
                self._chord_abort_counts[reason] += 1

        if not used_chord:
            # first try BFGS.  You could also try L-BFGS by setting limited_memory=True in the options dictionary, which might be faster.  However, BFGS appears
            # to generally result in solutions closer to optimality.
            res = self.minimize_boozer_penalty_constraints_LBFGS(constraint_weight=self.constraint_weight, iota=iota, G=G,
                                                                 tol=self.options['bfgs_tol'], maxiter=self.options['bfgs_maxiter'], verbose=self.options['verbose'], limited_memory=self.options['limited_memory'],
                                                                 weight_inv_modB=self.options['weight_inv_modB'],
                                                                 iota_collapse_fraction=iota_collapse_fraction,
                                                                 iota_reference=iota_reference)
            iota, G = res['iota'], res['G']

            # A collapsed BFGS solve is already a failure; a Newton polish would
            # only converge to the same near-axis state.
            if res['iota_collapsed']:
                return res

        ## polish off using Newton's method
        self.need_to_run_code = True
        return self.minimize_boozer_penalty_constraints_newton(constraint_weight=self.constraint_weight, iota=iota, G=G,
                                                               verbose=self.options['verbose'], tol=self.options['newton_tol'], maxiter=self.options['newton_maxiter'],
                                                               weight_inv_modB=self.options['weight_inv_modB'])

    def boozer_penalty_constraints_vectorized(self, dofs, derivatives=0, constraint_weight=1., optimize_G=False, weight_inv_modB=True):
        """
        Replacement for the previous `boozer_penalty_constraints` function, which has issues on ubuntu.  It
        is much faster and uses less memory since it calls a vectorized implementation in cpp. This is
        especially true when `derivatives=2`, i.e., when the Hessian is requested.

        Args:
            dofs (ndarray): The degrees of freedom of the Surface object, followed by the value of iota and G.
                e.g. ``[surface.x, iota, G]`` or ``[surface.x, iota]`` if ``optimize_G=False``.
            derivatives (int, Optional): 0 if no derivatives are requested, 1 if first derivatives are requested.
            constraint_weight (float, Optional): The weight of the label constraint used when solving Boozer least squares.
            optimize_G (bool, Optional): True if G is a variable in the optimization problem, False otherwise.
            weight_inv_modB (bool, Optional): If True, weight the residual by modB so that it does not scale with coil currents. Defaults to True.
        
        Returns:
            tuple: ``(r, J, H)`` The residual vector, the Jacobian of the optimization problem, and the Hessian of the optimization problem.
            If ``derivatives=0``, then ``J`` and ``H`` are None. If ``derivatives=1``, then ``H`` is None.
        """

        assert derivatives in [0, 1, 2]
        if optimize_G:
            sdofs = dofs[:-2]
            iota = dofs[-2]
            G = dofs[-1]
        else:
            sdofs = dofs[:-1]
            iota = dofs[-1]
            G = 2. * np.pi * np.sum(np.abs([coil.current.get_value() for coil in self.biotsavart._coils])) * (constants.mu_0 / (2 * np.pi))

        s = self.surface
        nphi = s.quadpoints_phi.size
        ntheta = s.quadpoints_theta.size
        nsurfdofs = sdofs.size

        s.set_dofs(sdofs)

        surface = self.surface
        biotsavart = self.biotsavart
        x = surface.gamma()
        xphi = surface.gammadash1()
        xtheta = surface.gammadash2()
        nphi = x.shape[0]
        ntheta = x.shape[1]

        xsemiflat = x.reshape((x.size//3, 3)).copy()
        biotsavart.set_points(xsemiflat)
        biotsavart.compute(derivatives)
        B = biotsavart.B().reshape((nphi, ntheta, 3))

        if derivatives >= 1:
            dx_dc = surface.dgamma_by_dcoeff()
            dxphi_dc = surface.dgammadash1_by_dcoeff()
            dxtheta_dc = surface.dgammadash2_by_dcoeff()
            dB_dx = biotsavart.dB_by_dX().reshape((nphi, ntheta, 3, 3))

        if derivatives == 2:
            d2B_by_dXdX = biotsavart.d2B_by_dXdX().reshape((nphi, ntheta, 3, 3, 3))

        num_res = 3 * s.quadpoints_phi.size * s.quadpoints_theta.size
        if derivatives == 0:
            val = sopp.boozer_residual(G, iota, xphi, xtheta, B, weight_inv_modB)
            boozer = val,
        elif derivatives == 1:
            val, dval = sopp.boozer_residual_ds(G, iota, B, dB_dx, xphi, xtheta, dx_dc, dxphi_dc, dxtheta_dc, weight_inv_modB)
            boozer = val, dval
        elif derivatives == 2:
            val, dval, d2val = sopp.boozer_residual_ds2(G, iota, B, dB_dx, d2B_by_dXdX, xphi, xtheta, dx_dc, dxphi_dc, dxtheta_dc, weight_inv_modB)
            boozer = val, dval, d2val

        # normalizing the residuals here
        boozer = tuple([b/num_res for b in boozer])

        lab = self.label.J()

        rnl = boozer[0]
        rl = np.sqrt(constraint_weight) * (lab-self.targetlabel)
        rz = np.sqrt(constraint_weight) * (s.gamma()[0, 0, 2] - 0.)
        r = rnl + 0.5*rl**2 + 0.5*rz**2

        if derivatives == 0:
            return r

        dl = np.zeros(dofs.shape)
        drz = np.zeros(dofs.shape)
        dl[:nsurfdofs] = self.label.dJ(partials=True)(s)
        drz[:nsurfdofs] = s.dgamma_by_dcoeff()[0, 0, 2, :]

        Jnl = boozer[1]
        if not optimize_G:
            Jnl = Jnl[:-1]

        drl = np.sqrt(constraint_weight) * dl
        drz = np.sqrt(constraint_weight) * drz
        J = Jnl + rl * drl + rz * drz

        if derivatives == 1:
            return r, J

        Hnl = boozer[2]
        if not optimize_G:
            Hnl = Hnl[:-1, :-1]

        d2rl = np.zeros((dofs.shape[0], dofs.shape[0]))
        d2rl[:nsurfdofs, :nsurfdofs] = np.sqrt(constraint_weight)*self.label.d2J_by_dsurfacecoefficientsdsurfacecoefficients()
        H = Hnl + drl[:, None] @ drl[None, :] + drz[:, None] @ drz[None, :] + rl * d2rl

        return r, J, H

    def boozer_exact_constraints(self, xl, derivatives=0, optimize_G=True):
        r"""
        This function returns the optimality conditions corresponding to the minimization problem

        .. math::
            \text{min}_x ~J(x)

        subject to 

        .. math::
            l - l_0 &= 0 \\
            z(\varphi=0,\theta=0) - 0 &= 0

        The function can additionally return the first derivatives of these optimality conditions.

        Args:
            xl (ndarray): The degrees of freedom of the Surface object, followed by the value of iota and G.
                e.g. ``[surface.x, iota, G]`` or ``[surface.x, iota]`` if ``optimize_G=False``.
            derivatives (int, Optional): 0 if no derivatives are requested, 1 if first derivatives are requested.
            optimize_G (bool, Optional): True if G is a variable in the optimization problem, False otherwise.

        Returns:
            If ``derivatives=0``, return ``res`` the residual of the optimization problem.
            If ``derivatives=1``, return ``(res, dres)`` the residual and the Jacobian of the optimization problem.
        """
        assert derivatives in [0, 1]
        if optimize_G:
            sdofs = xl[:-4]
            iota = xl[-4]
            G = xl[-3]
        else:
            sdofs = xl[:-3]
            iota = xl[-3]
            G = None
        lm = xl[-2:]
        s = self.surface
        biotsavart = self.biotsavart
        s.set_dofs(sdofs)
        nsurfdofs = sdofs.size

        boozer = boozer_surface_residual(s, iota, G, biotsavart, derivatives=derivatives+1)
        r, J = boozer[0:2]

        dl = np.zeros((xl.shape[0]-2,))

        l = self.label.J()
        dl[:nsurfdofs] = self.label.dJ(partials=True)(s)
        drz = np.zeros((xl.shape[0]-2,))
        g = [l-self.targetlabel]
        rz = (s.gamma()[0, 0, 2] - 0.)
        drz[:nsurfdofs] = s.dgamma_by_dcoeff()[0, 0, 2, :]

        res = np.zeros(xl.shape)
        res[:-2] = np.sum(r[:, None]*J, axis=0) - lm[-2] * dl - lm[-1] * drz
        res[-2] = g[0]
        res[-1] = rz
        if derivatives == 0:
            return res

        H = boozer[2]

        d2l = np.zeros((xl.shape[0]-2, xl.shape[0]-2))
        d2l[:nsurfdofs, :nsurfdofs] = self.label.d2J_by_dsurfacecoefficientsdsurfacecoefficients()

        dres = np.zeros((xl.shape[0], xl.shape[0]))
        dres[:-2, :-2] = J.T @ J + np.sum(r[:, None, None] * H, axis=0) - lm[-2]*d2l
        dres[:-2, -2] = -dl
        dres[:-2, -1] = -drz

        dres[-2, :-2] = dl
        dres[-1, :-2] = drz
        return res, dres

    def _chord_cache_key(self, *, optimize_G, weight_inv_modB, constraint_weight):
        """
        Key of everything, apart from the values of the surface and coil dofs, that decides
        whether a stored Hessian factorization belongs to the current BoozerLS problem: the
        surface representation and quadrature, the coil dof layout, the label and its target,
        and the solver settings. A factor is reused only under an equal key.
        """
        s, bs = self.surface, self.biotsavart
        return (
            type(s).__name__, int(s.nfp), bool(s.stellsym), tuple(s.local_full_dof_names),
            tuple(np.asarray(s.quadpoints_phi, dtype=float).tolist()),
            tuple(np.asarray(s.quadpoints_theta, dtype=float).tolist()),
            tuple(bs.full_dof_names), tuple(np.asarray(bs.dofs_free_status, dtype=bool).tolist()),
            type(self.label).__name__, float(self.targetlabel),
            float(constraint_weight), bool(weight_inv_modB), bool(optimize_G),
        )

    def _record_chord_plu(self, key, coil_dofs, x, PLU, **key_args):
        """
        Store copies of a converged solve's Hessian factors as the most recent cache entry.
        ``key`` and ``coil_dofs`` are the compatibility key and the coil dof vector taken when
        the solve started, and ``key_args`` the arguments of that key. If either has changed
        since, the factors would be filed under the wrong problem, so they are refused.
        """
        if self._chord_cache_key(**key_args) != key or not np.array_equal(self.biotsavart.full_x, coil_dofs):
            raise RuntimeError("The coils or the problem settings changed during the BoozerLS Newton solve, "
                               "so its Hessian factorization does not belong to the current problem.")
        entry = _ChordFactor(key, np.array(x, dtype=float), np.array(coil_dofs, dtype=float),
                             tuple(np.array(M, dtype=float) for M in PLU))
        self._chord_cache = [entry] + [
            e for e in self._chord_cache
            if not (e.key == key and np.array_equal(e.x, entry.x) and np.array_equal(e.coil_dofs, entry.coil_dofs))]
        del self._chord_cache[_CHORD_CACHE_SIZE:]

    def _lookup_chord_plu(self, key, x_start):
        """
        Return the factors of the cache entry with an equal key that is closest to the current
        problem, and make that entry the most recent one; ``None`` if no entry matches. Entries
        are ranked by the relative distance of their coil dofs to the current coil dofs, and
        ties by the distance of their solution to ``x_start``: a caller that restarts every
        trial from the same old surface still gets the factor of the nearest coils.
        """
        coil_dofs = np.asarray(self.biotsavart.full_x, dtype=float)
        best, best_rank = None, None
        for idx, entry in enumerate(self._chord_cache):
            if entry.key != key:
                continue
            rank = (_relative_coil_distance(entry.coil_dofs, coil_dofs), float(np.linalg.norm(entry.x - x_start)))
            if best is None or rank < best_rank:
                best, best_rank = idx, rank
        if best is None:
            return None
        entry = self._chord_cache.pop(best)
        self._chord_cache.insert(0, entry)
        return entry.PLU

    def _forget_chord_plu(self, coil_dofs):
        """Drop the cache entries whose coil dofs equal ``coil_dofs``, after a failed solve there."""
        self._chord_cache = [e for e in self._chord_cache if not np.array_equal(e.coil_dofs, coil_dofs)]

    def _minimize_boozer_penalty_constraints_chord_newton(self, *, tol, accept_tol, maxiter, constraint_weight, iota, G, PLU,
                                                         max_total_iters=None, weight_inv_modB=True, verbose=False,
                                                         iota_collapse_fraction=None, iota_reference=None):
        """
        Chord-Newton solve of the BoozerLS penalty problem, x <- x - t H0^{-1} grad J(x), where H0 = P L U
        is a Hessian factorization from an earlier solve. The step length t is found by backtracking
        from 1 (Armijo condition, or a 5% drop of the gradient norm without an increase of J). Each
        iteration costs one gradient evaluation and two triangular solves instead of a Hessian
        assembly and factorization.

        If the iteration stalls or fails after it has made clear progress (or is already within
        ``accept_tol``), H0 is replaced once by the exact Hessian at the current iterate, and up to
        six more iterations are allowed within ``max_total_iters``.

        Returns:
            tuple: ``(converged, x, reason)``. ``reason`` is None on success and otherwise one of
            ``CHORD_NEWTON_ABORT_REASONS``. On failure the surface dofs are restored to their
            values at entry and ``x`` is the starting point.
        """
        s = self.surface
        optimize_G = G is not None
        initial_dofs = s.get_dofs().copy()
        x0 = np.concatenate((initial_dofs, [iota, G] if optimize_G else [iota]))
        iota_index = -2 if optimize_G else -1
        nsurf = initial_dofs.size
        x = x0.copy()
        norm = np.nan
        refreshes = 0

        def abort(iters, reason):
            s.set_dofs(initial_dofs)
            if verbose:
                print(f"CHORD-NEWTON warm-start - False  reason={reason}, iter={iters}, "
                      f"iota={float(x[iota_index]):.16f}, ||grad||_2 = {float(norm):.3e}, "
                      f"refreshes={refreshes}", flush=True)
            return False, x0, reason

        def converged(iters):
            s.set_dofs(x[:nsurf])
            if verbose:
                print(f"CHORD-NEWTON warm-start - True  iter={iters}, iota={x[iota_index]:.16f}, ||grad||_2 = {norm:.3e}", flush=True)
            return True, x, None

        if not (isinstance(PLU, tuple) and len(PLU) == 3):
            return abort(0, 'invalid_plu')
        P, L, U = PLU
        if any(getattr(M, "shape", None) != (x0.size, x0.size) for M in PLU):
            return abort(0, 'plu_shape_mismatch')

        iota_floor = None
        if iota_collapse_fraction is not None:
            iota_floor = iota_collapse_fraction * abs(iota if iota_reference is None else iota_reference)
            if abs(x0[iota_index]) < iota_floor:
                return abort(0, 'iota_floor')

        def fun(x_vec, derivatives=1):
            return self.boozer_penalty_constraints_vectorized(x_vec, derivatives=derivatives, constraint_weight=constraint_weight,
                                                              optimize_G=optimize_G, weight_inv_modB=weight_inv_modB)

        val, grad = fun(x)
        if not (np.isfinite(val) and np.all(np.isfinite(grad))):
            return abort(0, 'nonfinite_start')
        norm = float(np.linalg.norm(grad))
        initial_norm, initial_val = norm, val
        if norm <= tol:
            return converged(0)

        iter_limit = int(maxiter)
        hard_limit = iter_limit if max_total_iters is None else max(iter_limit, int(max_total_iters))
        refresh_extra_iters = min(6, max(0, hard_limit - iter_limit))
        accepted_steps = 0
        iters_since_refresh = 0
        norm_at_refresh = initial_norm
        H = None
        fresh_hessian = False
        it = 0

        def refresh():
            # Replace the factor by the exact Hessian at x. Allowed once per solve, and only
            # after clear progress, so that a hopeless start does not pay for a factorization.
            nonlocal P, L, U, H, val, grad, norm, refreshes, iters_since_refresh, norm_at_refresh, fresh_hessian, iter_limit
            if refreshes >= 1 or (it >= iter_limit and refresh_extra_iters == 0):
                return False
            made_progress = accepted_steps >= 1 and val < initial_val and norm < 0.8 * initial_norm
            if not (norm <= accept_tol or made_progress):
                return False
            if iota_floor is not None and abs(x[iota_index]) < iota_floor:
                return False
            val_h, grad_h, H_h = fun(x, derivatives=2)
            if not (np.isfinite(val_h) and np.all(np.isfinite(grad_h)) and np.all(np.isfinite(H_h))):
                return False
            try:
                P, L, U = lu(H_h)
            except (LinAlgError, ValueError):
                return False
            H, val, grad = H_h, val_h, grad_h
            norm = float(np.linalg.norm(grad))
            refreshes += 1
            iters_since_refresh = 0
            norm_at_refresh = norm
            fresh_hessian = True
            if refresh_extra_iters > 0:
                iter_limit = min(hard_limit, max(iter_limit, it + refresh_extra_iters))
            return True

        while it < iter_limit:
            it += 1
            failure = None
            try:
                dx = forward_solve(P, L, U, grad)
                if fresh_hessian and norm < 1e-9:
                    # near convergence, one step of iterative refinement against the exact Hessian
                    dx = dx + forward_solve(P, L, U, grad - H @ dx)
            except (LinAlgError, ValueError):
                failure = 'lu_solve_error'
            fresh_hessian = False
            if failure is None and not np.all(np.isfinite(dx)):
                failure = 'nonfinite_dx'
            if failure is None:
                # A stale Hessian can stop being positive definite along grad.
                slope = -float(np.dot(grad, dx))
                if not np.isfinite(slope) or slope >= 0.:
                    failure = 'not_descent'
            if failure is None:
                # the reason if no trial is accepted: every trial below the iota floor, no trial
                # with a finite objective, or finite trials without enough decrease
                failure = 'iota_floor'
                step = 1.
                for _ in range(6):
                    x_trial = x - step * dx
                    if iota_floor is not None and abs(x_trial[iota_index]) < iota_floor:
                        step *= 0.5
                        continue
                    if failure == 'iota_floor':
                        failure = 'nonfinite_trial'
                    val_trial, grad_trial = fun(x_trial)
                    if np.isfinite(val_trial) and np.all(np.isfinite(grad_trial)):
                        failure = 'backtrack_exhausted'
                        norm_trial = float(np.linalg.norm(grad_trial))
                        if val_trial <= val + 1e-4 * step * slope or (
                                norm_trial <= 0.95 * norm and val_trial <= val + max(1e-12 * abs(val), 1e-24)):
                            failure = None
                            break
                    step *= 0.5

            if failure is not None:
                if refresh():
                    if norm <= tol:
                        return converged(it - 1)
                    continue
                if failure not in ('lu_solve_error', 'nonfinite_dx') and norm <= accept_tol:
                    return converged(it - 1)
                return abort(it - 1, failure)

            x, val, grad, norm = x_trial, val_trial, grad_trial, norm_trial
            accepted_steps += 1
            iters_since_refresh += 1
            if norm <= tol:
                return converged(it)
            # Linear convergence this slow means the factor is too far from the current Hessian.
            if refreshes == 0:
                if it >= 8 and norm > 0.1 * initial_norm and norm > 1e-6:
                    if not refresh():
                        return abort(it, 'stall_pre_refresh')
                    continue
                if it == iter_limit and it < hard_limit and refresh():
                    continue
            elif iters_since_refresh >= 8 and norm > 0.1 * norm_at_refresh and norm > 1e-6:
                return abort(it, 'stall_post_refresh')

        if norm <= accept_tol:
            return converged(it)
        return abort(it, 'iter_limit')

    def minimize_boozer_penalty_constraints_LBFGS(self, tol=1e-3, maxiter=1000, constraint_weight=1., iota=0., G=None, limited_memory=True, weight_inv_modB=True, verbose=False, *, iota_collapse_fraction=None, iota_reference=None):
        r"""
        This function uses L-BFGS to find the surface that approximately solves

        .. math::
            \text{min}_x ~J(x) + \frac{1}{2} w_c (l - l_0)^2
                                 + \frac{1}{2} w_c (z(\varphi=0, \theta=0) - 0)^2

        where :math:`J(x) = \frac{1}{2}\mathbf r(x)^T \mathbf r(x)`, and :math:`\mathbf r(x)` contains
        the Boozer residuals at quadrature points :math:`1,\dots,n`.

        Args:
            tol (float, Optional): The tolerance for the optimization. Defaults to 1e-3.
            maxiter (int, Optional): The maximum number of iterations for the optimization. Defaults to 1000.
            constraint_weight (float, Optional): The weight of the label constraint used when solving Boozer least squares.
            iota (float, Optional): The initial guess for the value of the rotational transform on the surface. Defaults to 0.
            G (float, Optional): The initial guess for the value of G on the surface. Defaults to None.
            limited_memory (bool, Optional): If True, use the limited memory version of L-BFGS. Defaults to True.
            weight_inv_modB (bool, Optional): If True, weight the residual by modB so that it does not scale with coil currents. Defaults to True.
            verbose (bool, Optional): If True, print the optimization progress. Defaults to False.
            iota_collapse_fraction (float, Optional): If set, stop the solve and report failure as soon as ``|iota|``
                drops below ``iota_collapse_fraction * |iota_reference|``. Defaults to None (no guard).
            iota_reference (float, Optional): Reference value for the guard. Defaults to None, which uses ``iota``.

        Returns:
            res (dict): A dictionary containing the results of the optimization. The dictionary contains the following keys in addition
            to others:

                - 'fun': the value of the objective function at the solution
                - 'gradient': the gradient of the objective function at the solution
                - 'iter': the number of iterations taken to converge
                - 'info': the optimization result
                - 'success': True if the optimization converged, False otherwise
                - 'G': the value of G on the surface
                - 's': the surface object
                - 'iota': the value of iota on the surface
                - 'iota_collapsed': True if the iota-collapse guard stopped the solve
                - 'weight_inv_modB': the value of weight_inv_modB used in the optimization
                - 'type': the type of optimization used

        """
        _check_iota_collapse_arguments(iota_collapse_fraction, iota_reference)
        if not self.need_to_run_code:
            return self.res

        s = self.surface
        if G is None:
            x = np.concatenate((s.get_dofs(), [iota]))
        else:
            x = np.concatenate((s.get_dofs(), [iota, G]))

        def fun(x): return self.boozer_penalty_constraints_vectorized(x, derivatives=1, constraint_weight=constraint_weight, optimize_G=G is not None, weight_inv_modB=weight_inv_modB)

        method = 'L-BFGS-B' if limited_memory else 'BFGS'
        options = {'maxiter': maxiter, 'gtol': tol}
        if limited_memory:
            options['maxcor'] = 200
            options['ftol'] = tol

        callback = None
        if iota_collapse_fraction is not None:
            iota_index = -1 if G is None else -2
            iota_floor = iota_collapse_fraction * abs(iota if iota_reference is None else iota_reference)

            def callback(intermediate_result):
                # scipy stops the solve with status 99 when the callback raises StopIteration.
                if abs(intermediate_result.x[iota_index]) < iota_floor:
                    raise StopIteration

        res = minimize(
            fun, x, jac=True, method=method,
            options=options, callback=callback)
        iota_collapsed = iota_collapse_fraction is not None and res.status == 99

        resdict = {
            "fun": res.fun, "gradient": res.jac, "iter": res.nit, "info": res, "success": res.success, "G": None,
            'weight_inv_modB': weight_inv_modB, 'type': 'ls', 'iota_collapsed': iota_collapsed
        }
        if G is None:
            s.set_dofs(res.x[:-1])
            iota = res.x[-1]
        else:
            s.set_dofs(res.x[:-2])
            iota = res.x[-2]
            G = res.x[-1]
            resdict['G'] = G
        resdict['s'] = s
        resdict['iota'] = iota

        self.res = resdict
        self.need_to_run_code = False
        self._invalidate_children()

        if verbose:
            print(f"{method} solve - {resdict['success']}  iter={resdict['iter']}, iota={resdict['iota']:.16f}, ||grad||_inf = {np.linalg.norm(resdict['gradient'], ord=np.inf):.3e}", flush=True)

        return resdict

    def minimize_boozer_penalty_constraints_newton(self, tol=1e-12, maxiter=10, constraint_weight=1., iota=0., G=None, stab=0., weight_inv_modB=True, verbose=False):
        """
        This function does the same as :mod:`minimize_boozer_penalty_constraints_LBFGS`, but instead of LBFGS it uses
        Newton's method.

        Args:
            tol (float, Optional): The tolerance for the optimization. Defaults to 1e-12.
            maxiter (int, Optional): The maximum number of iterations for the optimization. Defaults to 10.
            constraint_weight (float, Optional): The weight of the label constraint used when solving Boozer least squares.
            iota (float, Optional): The initial guess for the value of the rotational transform on the surface. Defaults to 0.
            G (float, Optional): The initial guess for the value of G on the surface. Defaults to None.
            stab (float, Optional): The stabilization parameter for the Newton method. Defaults to 0.
            weight_inv_modB (bool, Optional): If True, weight the residual by modB so that it does not scale with coil currents. Defaults to True.
            verbose (bool, Optional): If True, print the optimization progress. Defaults to False.
        
        Returns:
            dict: A dictionary containing the results of the optimization. The dictionary contains the following keys in addition
            to others:

                - 'residual': the value of the residual at the solution
                - 'jacobian': the value of the Jacobian at the solution
                - 'hessian': the value of the Hessian at the solution
                - 'iter': the number of iterations taken to converge
                - 'success': True if the optimization converged, False otherwise
                - 'G': the value of G on the surface
                - 'iota': the value of iota on the surface
                - 'PLU': the LU decomposition of the hessian
                - 'type': 'ls'.
                - 'weight_inv_modB': the value of weight_inv_modB used in the optimization
        """
        if not self.need_to_run_code:
            return self.res

        s = self.surface
        if G is None:
            x = np.concatenate((s.get_dofs(), [iota]))
        else:
            x = np.concatenate((s.get_dofs(), [iota, G]))
        i = 0
        chord_key_args = dict(optimize_G=G is not None, weight_inv_modB=weight_inv_modB, constraint_weight=constraint_weight)
        keep_factor = self.options.get('chord_newton_warmstart', False)
        if keep_factor:
            chord_key = self._chord_cache_key(**chord_key_args)
            chord_coil_dofs = np.array(self.biotsavart.full_x, dtype=float)

        val, dval, d2val = self.boozer_penalty_constraints_vectorized(x, derivatives=2, constraint_weight=constraint_weight, optimize_G=G is not None, weight_inv_modB=weight_inv_modB)

        norm = np.linalg.norm(dval)
        initial_norm = norm
        initial_dofs = s.get_dofs().copy()
        initial_iota, initial_G = iota, G
        while i < maxiter and norm > tol:
            d2val += stab*np.identity(d2val.shape[0])
            dx = np.linalg.solve(d2val, dval)
            if norm < 1e-9:
                dx += np.linalg.solve(d2val, dval - d2val@dx)
            x = x - dx
            val, dval, d2val = self.boozer_penalty_constraints_vectorized(x, derivatives=2, constraint_weight=constraint_weight, optimize_G=G is not None, weight_inv_modB=weight_inv_modB)
            norm = np.linalg.norm(dval)
            i = i+1

        # Get residual for output - vectorized version returns scalar objective
        # We use the gradient norm as a proxy for the residual norm
        r = dval  # Use gradient as residual representation

        # lu() rejects a non-finite Hessian; a diverged solve has no usable factor.
        PLU = lu(d2val) if np.all(np.isfinite(d2val)) else None
        res = {
            "residual": r, "jacobian": dval, "hessian": d2val, "iter": i, "success": norm <= tol, "G": None,
            "PLU": PLU, "vjp": partial(boozer_surface_dlsqgrad_dcoils_vjp, weight_inv_modB=weight_inv_modB),
            "type": "ls", "weight_inv_modB": weight_inv_modB
        }
        if _boozer_newton_solve_persists(res['success'], norm, initial_norm):
            if G is None:
                s.set_dofs(x[:-1])
                iota = x[-1]
            else:
                s.set_dofs(x[:-2])
                iota = x[-2]
                G = x[-1]
                res['G'] = G
        else:
            # Restore the start point; the factor belongs to the rejected iterate.
            s.set_dofs(initial_dofs)
            iota, G = initial_iota, initial_G
            res['G'] = G
            res['PLU'] = None
        res['iota'] = iota

        self.res = res
        self.need_to_run_code = False
        self._invalidate_children()
        # Only a converged solve hands its factorization to later Chord-Newton warm starts.
        if keep_factor and res['success'] and res['PLU'] is not None:
            self._record_chord_plu(chord_key, chord_coil_dofs, x, res['PLU'], **chord_key_args)

        if verbose:
            print(f"NEWTON solve - {res['success']}  iter={res['iter']}, iota={res['iota']:.16f}, ||grad||_inf = {np.linalg.norm(res['jacobian'], ord=np.inf):.3e}", flush=True)

        return res

    def minimize_boozer_penalty_constraints_ls(self, tol=1e-12, maxiter=10, constraint_weight=1., iota=0., G=None, method='lm', weight_inv_modB=True):
        """
        This function does the same as :mod:`minimize_boozer_penalty_constraints_LBFGS`, but instead of LBFGS it
        uses a nonlinear least squares algorithm when ``method='lm'``.  Options for the method 
        are the same as for :mod:`scipy.optimize.least_squares`. If ``method='manual'``, then a 
        damped Gauss-Newton method is used.

        Args:
            tol (float, Optional): The tolerance for the optimization. Defaults to 1e-12.
            maxiter (int, Optional): The maximum number of iterations for the optimization. Defaults to 10.
            constraint_weight (float, Optional): The weight of the label constraint used when solving Boozer least squares.
            iota (float, Optional): The initial guess for the value of the rotational transform on the surface. Defaults to 0.
            G (float, Optional): The initial guess for the value of G on the surface. Defaults to None.
            method (str, Optional): The method to use for the optimization. Defaults to 'lm'.
            weight_inv_modB (bool, Optional): If True, weight the residual by modB so that it does not scale with coil currents. Defaults to True.

        Returns:
            res (dict): A dictionary containing the results of the optimization. The dictionary contains the following keys in addition
            to others:

                - 'residual': the value of the residual at the solution
                - 'gradient': the value of the gradient at the solution
                - 'jacobian': the value of the jacobian at the solution
                - 'success': True if the optimization converged, False otherwise
                - 'G': the value of G on the surface
                - 's': the surface object
                - 'iota': the value of iota on the surface
        """

        if not self.need_to_run_code:
            return self.res

        s = self.surface
        if G is None:
            x = np.concatenate((s.get_dofs(), [iota]))
        else:
            x = np.concatenate((s.get_dofs(), [iota, G]))
        norm = 1e10
        initial_dofs = s.get_dofs().copy()
        initial_iota, initial_G = iota, G
        if method == 'manual':
            i = 0
            lam = 1.
            r, J = self._get_residual_vector_and_jacobian(
                x, constraint_weight, G is not None, weight_inv_modB)
            b = J.T@r
            JTJ = J.T@J
            norm = np.linalg.norm(b)
            initial_norm = norm
            while i < maxiter and norm > tol:
                if not (np.all(np.isfinite(JTJ)) and np.all(np.isfinite(b))):
                    break
                dx = np.linalg.solve(JTJ + lam * np.diag(np.diag(JTJ)), b)
                x -= dx
                r, J = self._get_residual_vector_and_jacobian(
                    x, constraint_weight, G is not None, weight_inv_modB)
                b = J.T@r
                JTJ = J.T@J
                norm = np.linalg.norm(b)
                lam *= 1/3
                i += 1
            resdict = {
                "residual": r, "gradient": b, "jacobian": JTJ, "success": norm <= tol
            }
            if _boozer_newton_solve_persists(resdict['success'], norm, initial_norm):
                if G is None:
                    s.set_dofs(x[:-1])
                    iota = x[-1]
                else:
                    s.set_dofs(x[:-2])
                    iota = x[-2]
                    G = x[-1]
                    resdict['G'] = G
            else:
                s.set_dofs(initial_dofs)
                iota = initial_iota
                if G is not None:
                    G = initial_G
                    resdict['G'] = G
            resdict['s'] = s
            resdict['iota'] = iota
            return resdict

        def fun(x): 
            return self._get_residual_vector_and_jacobian(
                x, constraint_weight, G is not None, weight_inv_modB)[0]

        def jac(x): 
            return self._get_residual_vector_and_jacobian(
                x, constraint_weight, G is not None, weight_inv_modB)[1]

        res = least_squares(fun, x, jac=jac, method=method, ftol=tol, xtol=tol, gtol=tol, x_scale=1.0, max_nfev=maxiter)
        resdict = {
            "info": res, "residual": res.fun, "gradient": res.grad, "jacobian": res.jac, "success": res.status > 0,
            "G": None,
        }
        # least_squares bounds its own trust-region steps, so only a non-finite
        # result counts as divergence here.
        if np.all(np.isfinite(res.x)):
            if G is None:
                s.set_dofs(res.x[:-1])
                iota = res.x[-1]
            else:
                s.set_dofs(res.x[:-2])
                iota = res.x[-2]
                G = res.x[-1]
                resdict['G'] = G
        else:
            s.set_dofs(initial_dofs)
            iota = initial_iota
            resdict['success'] = False
            if G is not None:
                G = initial_G
                resdict['G'] = G
        resdict['s'] = s
        resdict['iota'] = iota

        self.res = resdict
        self.need_to_run_code = False
        self._invalidate_children()
        return resdict

    def _get_residual_vector_and_jacobian(self, x, constraint_weight, optimize_G, weight_inv_modB):
        """Helper function to get residual vector and Jacobian for least_squares"""
        if optimize_G:
            sdofs = x[:-2]
            iota = x[-2]
            G = x[-1]
        else:
            sdofs = x[:-1]
            iota = x[-1]
            G = None
        nsurfdofs = sdofs.size
        s = self.surface
        num_res = 3 * s.quadpoints_phi.size * s.quadpoints_theta.size

        s.set_dofs(sdofs)
        # When G=None, boozer_surface_residual returns J without G column
        # When G is provided, it returns J with G column
        boozer = boozer_surface_residual(s, iota, G, self.biotsavart, derivatives=1, weight_inv_modB=weight_inv_modB)
        r = boozer[0] / np.sqrt(num_res)
        J = boozer[1] / np.sqrt(num_res)

        l = self.label.J()
        rl = np.sqrt(constraint_weight) * (l - self.targetlabel)
        rz = np.sqrt(constraint_weight) * (s.gamma()[0, 0, 2] - 0.)
        r = np.concatenate((r, [rl, rz]))

        # Get constraint derivatives - shape should match J shape (which already has correct number of columns)
        dl = np.zeros(J.shape[1])
        drz = np.zeros(J.shape[1])
        dl[:nsurfdofs] = self.label.dJ(partials=True)(s)
        drz[:nsurfdofs] = s.dgamma_by_dcoeff()[0, 0, 2, :]

        J = np.vstack((J, np.sqrt(constraint_weight) * dl[None, :], np.sqrt(constraint_weight) * drz[None, :]))
        return r, J

    def minimize_boozer_exact_constraints_newton(self, tol=1e-12, maxiter=10, iota=0., G=None, lm=[0., 0.]):
        r"""
        This function solves the constrained optimization problem

        .. math::
            \text{min}_x ~ J(x)

        subject to

        .. math::
            l - l_0 &= 0 \\
            z(\varphi=0,\theta=0) - 0 &= 0

        using the method of Lagrange multipliers and applying Newton's method. In the above,
        :math:`J(x) = \frac{1}{2}\mathbf r(x)^T \mathbf r(x)`, and :math:`\mathbf r(x)` contains
        the Boozer residuals at quadrature points :math:`1,\dots,n`.

        The final constraint is not necessary for stellarator symmetric surfaces as it is automatically
        satisfied by the stellarator symmetric surface parametrization.

        Args:
            tol (float, Optional): The tolerance for the optimization. Defaults to 1e-12.
            maxiter (int, Optional): The maximum number of iterations for the optimization. Defaults to 10.
            iota (float, Optional): The initial guess for the value of the rotational transform on the surface. Defaults to 0.
            G (float, Optional): The initial guess for the value of G on the surface. Defaults to None.
            lm (list, Optional): The initial guesses for the Lagrange multipliers. Defaults to [0., 0.].

        Returns:
            dict: A dictionary containing the results of the optimization. The dictionary contains the following keys in addition
            to others:

                - 'residual': the value of the residual at the solution
                - 'jacobian': the value of the jacobian at the solution
                - 'iter': the number of iterations taken to converge
                - 'success': True if the optimization converged, False otherwise
                - 'G': the value of G on the surface
                - 'lm': the value of the Lagrange multipliers
        """

        if not self.need_to_run_code:
            return self.res

        s = self.surface
        if G is not None:
            xl = np.concatenate((s.get_dofs(), [iota, G], lm))
        else:
            xl = np.concatenate((s.get_dofs(), [iota], lm))
        val, dval = self.boozer_exact_constraints(xl, derivatives=1, optimize_G=G is not None)
        norm = np.linalg.norm(val)
        initial_norm = norm
        initial_dofs = s.get_dofs().copy()
        initial_iota, initial_G = iota, G
        i = 0
        while i < maxiter and norm > tol:
            if s.stellsym:
                A = dval[:-1, :-1]
                b = val[:-1]
                dx = np.linalg.solve(A, b)
                if norm < 1e-9:  # iterative refinement for higher accuracy. TODO: cache LU factorisation
                    dx += np.linalg.solve(A, b-A@dx)
                xl[:-1] = xl[:-1] - dx
            else:
                dx = np.linalg.solve(dval, val)
                if norm < 1e-9:  # iterative refinement for higher accuracy. TODO: cache LU factorisation
                    dx += np.linalg.solve(dval, val-dval@dx)
                xl = xl - dx
            val, dval = self.boozer_exact_constraints(xl, derivatives=1, optimize_G=G is not None)
            norm = np.linalg.norm(val)
            i = i + 1

        if s.stellsym:
            lm = xl[-2]
        else:
            lm = xl[-2:]

        res = {
            "residual": val, "jacobian": dval, "iter": i, "success": norm <= tol, "lm": lm, "G": None,
        }
        if not _boozer_newton_solve_persists(res['success'], norm, initial_norm):
            s.set_dofs(initial_dofs)
            iota = initial_iota
            if G is not None:
                G = initial_G
                res['G'] = G
        elif G is not None:
            s.set_dofs(xl[:-4])
            iota = xl[-4]
            G = xl[-3]
            res['G'] = G
        else:
            s.set_dofs(xl[:-3])
            iota = xl[-3]
        res['s'] = s
        res['iota'] = iota

        self.res = res
        self.need_to_run_code = False
        self._invalidate_children()
        return res

    def solve_residual_equation_exactly_newton(self, tol=1e-10, maxiter=10, iota=0., G=None, verbose=False):
        """
        The function implements the BoozerExact approach by solving residual equation exactly using Newtons 
        method.  
        
        For Newton's method to be applied, we need the right balance of quadrature points, degrees
        of freedom and constraints.  For this reason, this function is only implemented for
        surfaces of type :obj:`~simsopt.geo.SurfaceXYZTensorFourier` right now.

        Given ``ntor``, ``mpol``, ``nfp`` and ``stellsym``, the surface is expected to be
        created in the following way::

            phis = np.linspace(0, 1/nfp, 2*ntor+1, endpoint=False)
            thetas = np.linspace(0, 1, 2*mpol+1, endpoint=False)
            s = SurfaceXYZTensorFourier(
                mpol=mpol, ntor=ntor, stellsym=stellsym, nfp=nfp,
                quadpoints_phi=phis, quadpoints_theta=thetas)

        Or the following two are also possible in the stellsym case::

            phis = np.linspace(0, 1/nfp, 2*ntor+1, endpoint=False)
            thetas = np.linspace(0, 0.5, mpol+1, endpoint=False)

        or::

            phis = np.linspace(0, 1/(2*nfp), ntor+1, endpoint=False)
            thetas = np.linspace(0, 1, 2*mpol+1, endpoint=False)

        and then::

            s = SurfaceXYZTensorFourier(
                mpol=mpol, ntor=ntor, stellsym=stellsym, nfp=nfp,
                quadpoints_phi=phis, quadpoints_theta=thetas)

        For the stellarator symmetric case, there is some redundancy between DOFs.  This is
        taken care of inside this function.

        In the non-stellarator-symmetric case, the surface has
        ``(2*ntor+1)*(2*mpol+1)`` many quadrature points and
        ``3*(2*ntor+1)*(2*mpol+1)`` many dofs.

        Equations:
            - Boozer residual in x, y, and z at all quadrature points
            - z(0, 0) = 0
            - label constraint (e.g. volume or flux)

        Unknowns:
            - Surface dofs
            - iota
            - G

        So we end up having ``3*(2*ntor+1)*(2*mpol+1) + 2`` equations and the
        same number of unknowns.

        In the stellarator-symmetric case, we have
        ``D = (ntor+1)*(mpol+1)+ ntor*mpol + 2*(ntor+1)*mpol + 2*ntor*(mpol+1)
        = 6*ntor*mpol + 3*ntor + 3*mpol + 1``
        many dofs in the surface. After calling ``surface.get_stellsym_mask()`` we have kicked out
        ``2*ntor*mpol + ntor + mpol``
        quadrature points, i.e. we have
        ``2*ntor*mpol + ntor + mpol + 1``
        quadrature points remaining. In addition we know that the x coordinate of the
        residual at phi=0=theta is also always satisfied. In total this
        leaves us with
        ``3*(2*ntor*mpol + ntor + mpol) + 2`` equations for the boozer residual, plus
        1 equation for the label,
        which is the same as the number of surface dofs + 2 extra unknowns
        given by iota and G.

        Args:
            tol (float, Optional): The tolerance for the optimization. Defaults to 1e-10.
            maxiter (int, Optional): The maximum number of iterations for the optimization. Defaults to 10.
            iota (float, Optional): The initial guess for the value of the rotational transform on the surface. Defaults to 0.
            G (float, Optional): The initial guess for the value of G on the surface. Defaults to None.
            verbose (bool, Optional): If True, print the optimization progress. Defaults to False.
        
        Returns:
            dict: A dictionary containing the results of the optimization. The dictionary contains the following keys in addition
            to others:

                - 'residual': the value of the residual at the solution
                - 'jacobian': the value of the jacobian at the solution
                - 'iter': the number of iterations taken to converge
                - 'success': True if the optimization converged, False otherwise
                - 'G': the value of G on the surface
                - 's': the surface object
                - 'iota': the value of iota on the surface
                - 'PLU': the LU decomposition of the jacobian
                - 'mask': a mask for the residuals that are not used in the optimization
                - 'type': 'exact'.
                - 'vjp': the vector-Jacobian product for the optimization
        """
        if not self.need_to_run_code:
            return self.res

        from simsopt.geo.surfacexyztensorfourier import SurfaceXYZTensorFourier
        s = self.surface
        if not isinstance(s, SurfaceXYZTensorFourier):
            raise RuntimeError('Exact solution of Boozer Surfaces only supported for SurfaceXYZTensorFourier')

        # In the case of stellarator symmetry, some of the information is
        # redundant, since the coordinates at (-phi, -theta) are the same (up
        # to sign changes) to those at (phi, theta). In addition, for stellsym
        # surfaces and stellsym magnetic fields, the residual in the x
        # component is always satisfied at phi=theta=0, so we ignore that one
        # too. The mask object below is True for those parts of the residual
        # that we need to keep, and False for those that we ignore.
        m = s.get_stellsym_mask()
        mask = np.concatenate((m[..., None], m[..., None], m[..., None]), axis=2)
        if s.stellsym:
            mask[0, 0, 0] = False
        mask = mask.flatten()

        label = self.label
        if G is None:
            G = 2. * np.pi * np.sum(np.abs([c.current.get_value() for c in self.biotsavart.coils])) * (constants.mu_0 / (2 * np.pi))
        x = np.concatenate((s.get_dofs(), [iota, G]))
        i = 0
        r, J = boozer_surface_residual(s, iota, G, self.biotsavart, derivatives=1)
        norm = 1e6
        while i < maxiter:
            if s.stellsym:
                b = np.concatenate((r[mask], [(label.J()-self.targetlabel)]))
            else:
                b = np.concatenate((r[mask], [(label.J()-self.targetlabel), s.gamma()[0, 0, 2]]))
            norm = np.linalg.norm(b)
            if norm <= tol:
                break
            # A non-finite Jacobian means the iterate left the region where the field
            # is defined; stop here, before J is reduced to its masked rows.
            if not np.all(np.isfinite(J)):
                break
            if s.stellsym:
                J = np.vstack((
                    J[mask, :],
                    np.concatenate((label.dJ(partials=True)(s), [0., 0.])),
                ))
            else:
                J = np.vstack((
                    J[mask, :],
                    np.concatenate((label.dJ(partials=True)(s), [0., 0.])),
                    np.concatenate((s.dgamma_by_dcoeff()[0, 0, 2, :], [0., 0.]))
                ))
            dx = np.linalg.solve(J, b)
            dx += np.linalg.solve(J, b-J@dx)
            x -= dx
            s.set_dofs(x[:-2])
            iota = x[-2]
            G = x[-1]
            i += 1
            r, J = boozer_surface_residual(s, iota, G, self.biotsavart, derivatives=1)

        if s.stellsym:
            J = np.vstack((
                J[mask, :],
                np.concatenate((label.dJ(partials=True)(s), [0., 0.])),
            ))
        else:
            J = np.vstack((
                J[mask, :],
                np.concatenate((label.dJ(partials=True)(s), [0., 0.])),
                np.concatenate((s.dgamma_by_dcoeff()[0, 0, 2, :], [0., 0.]))
            ))

        # lu() rejects a non-finite matrix. Such a solve fails without a factor; a
        # finite solve keeps its factor even when it did not reach the tolerance.
        if np.all(np.isfinite(J)):
            PLU = lu(J)
            success = norm <= tol
        else:
            PLU = None
            success = False
        res = {
            "residual": r, "jacobian": J, "iter": i, "success": success, "G": G, "s": s, "iota": iota, "PLU": PLU,
            "mask": mask, 'type': 'exact', "vjp": boozer_surface_dexactresidual_dcoils_dcurrents_vjp
        }

        if verbose:
            print(f"NEWTON solve - {res['success']}  iter={res['iter']}, iota={res['iota']:.16f}, ||residual||_inf = {np.linalg.norm(res['residual'], ord=np.inf):.3e}", flush=True)

        self.res = res
        self.need_to_run_code = False
        self._invalidate_children()
        return res
