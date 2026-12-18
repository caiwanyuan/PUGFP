"""Uncertainty-guided circular phase fusion of polarization channels.

Inputs already refer to a common physical image grid. Channel order is
I0, I135, I45, I90. OLS phase estimates are combined using their fitted
phase variances and valid observations.

All reported variances condition on the fitted noise covariance, model,
selected channels and acceptance decisions. No claim of globally optimal
phase MSE, calibrated confidence or correct fringe order is made.
"""
from __future__ import annotations

import numpy as np

TAU = 2*np.pi
CHANNEL_ORDER = ('I0', 'I135', 'I45', 'I90')


def _phase_inputs(phase, variance, valid, xp=np):
    p, v, good = xp.asarray(phase, float), xp.asarray(variance, float), xp.asarray(valid, bool)
    if p.ndim not in (2, 3) or p.shape[0] != 4 or v.shape != p.shape or good.shape != p.shape:
        raise ValueError('Phase arrays must have equal (4,P) or (4,H,W) shapes')
    return p, v, good


def fuse_phase_channels(phase, variance, valid, *, gate_sigma=3.,
                        gate_max_rad=.25, variance_floor=1e-12, backend=None):
    """Inverse-variance circular fusion of phase-consistent reliable channels.

    The minimum-variance valid channel is retained as an anchor. A candidate
    must pass both an absolute circular phase-difference cap and a local
    standardized gate. Single-source output is exactly the input estimate.
    Fixed-weight delta-method variance and an unknown-correlation bound are
    returned separately. Gating and selection uncertainty are not included.
    """
    xp = np if backend is None else backend.xp
    p0, v0, good0 = _phase_inputs(phase, variance, valid, xp)
    if not np.isfinite(gate_sigma) or gate_sigma <= 0:
        raise ValueError('gate_sigma must be finite and positive')
    if not np.isfinite(gate_max_rad) or not 0 < gate_max_rad < np.pi/2:
        raise ValueError('gate_max_rad must lie in (0,pi/2)')
    if not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError('variance_floor must be finite and positive')
    shape = p0.shape[1:]; count = int(np.prod(shape))
    p, v = p0.reshape(4, count), v0.reshape(4, count)
    good = good0.reshape(4, count) & xp.isfinite(p) & xp.isfinite(v) & (v >= 0)
    any_good = good.any(0); index = xp.arange(count)
    anchor = xp.argmin(xp.where(good, v, xp.inf), axis=0)
    pa = xp.where(any_good, p[anchor, index], 0.)
    va = xp.where(any_good, v[anchor, index], 0.)
    pp = xp.where(good, p, pa[None])
    delta = xp.angle(xp.exp(1j*(pp-pa[None])))
    width = xp.minimum(gate_max_rad, gate_sigma*xp.sqrt(xp.where(good, v, 0.)+va[None]))
    accepted = good & (xp.abs(delta) <= width)
    accepted[anchor, index] = any_good
    inverse = xp.where(accepted, 1/xp.maximum(xp.where(good, v, variance_floor), variance_floor), 0.)
    denom = inverse.sum(0)
    if xp is np:
        weights = np.divide(inverse, denom[None], out=np.zeros_like(inverse), where=denom[None] > 0)
    else:
        # CuPy does not implement the NumPy ufunc ``where`` keyword. A safe
        # denominator prevents invalid intermediate arithmetic on masked sites.
        weights = xp.where(denom[None] > 0, inverse/xp.where(denom[None] > 0, denom[None], 1.), 0.)
    z = xp.sum(weights*xp.exp(1j*pp), axis=0); R = abs(z)
    numerical = any_good & (~xp.isfinite(R) | (R <= 1e-10))
    if xp is np:
        if numerical.any():
            weights[:, numerical] = 0
            weights[anchor[numerical], index[numerical]] = 1
            z[numerical] = np.exp(1j*pa[numerical]); R[numerical] = 1
    else:
        one_hot = anchor[None] == xp.arange(4)[:, None]
        weights = xp.where(numerical[None], one_hot.astype(weights.dtype), weights)
        z = xp.where(numerical, xp.exp(1j*pa), z)
        R = xp.where(numerical, 1., R)
    fused = xp.mod(xp.angle(z), TAU)
    n = (weights > 0).sum(0); used = any_good & (n >= 2)
    if xp is np:
        derivative = np.divide(weights*np.cos(pp-fused[None]), R[None],
                               out=np.zeros_like(weights), where=R[None] > 1e-10)
    else:
        derivative = xp.where(R[None] > 1e-10,
            weights*xp.cos(pp-fused[None])/xp.where(R[None] > 1e-10, R[None], 1.), 0.)
    safe_v = xp.where(good, v, 0.)
    propagated = xp.sum(derivative**2*safe_v, axis=0)
    bound = xp.sum(abs(derivative)*xp.sqrt(safe_v), axis=0)**2
    single = any_good & ~used
    fused[single], propagated[single], bound[single] = pa[single], va[single], va[single]
    spread = xp.sqrt(xp.sum(weights*xp.angle(xp.exp(1j*(pp-fused[None])))**2, axis=0))
    if xp is np:
        effective = np.divide(1., np.sum(weights**2, axis=0), out=np.zeros(count), where=any_good)
    else:
        effective = xp.where(any_good, 1./xp.where(any_good, xp.sum(weights**2, axis=0), 1.), 0.)
    result = {'phase': xp.where(any_good, fused, xp.nan),
              'variance': xp.where(any_good, propagated, xp.inf), 'valid': any_good,
              'variance_bound': xp.where(any_good, bound, xp.inf),
              'anchor_index': xp.where(any_good, anchor, 255).astype(xp.uint8),
              'n_contributors': n.astype(xp.uint8), 'effective_channels': effective,
              'used_fusion': used, 'circular_spread': xp.where(any_good, spread, xp.nan)}
    result = {k: value.reshape(shape) for k, value in result.items()}
    result['weights'] = weights.reshape((4,)+shape)
    result['accepted_channels'] = accepted.reshape((4,)+shape)
    result['fallback_reason_flags'] = {
        'no_valid_phase': (~any_good).reshape(shape),
        'only_one_consistent_channel': (any_good & (accepted.sum(0) < 2)).reshape(shape),
        'numerical_circular_mean_failure': numerical.reshape(shape)}
    return result


__all__ = ['fuse_phase_channels', 'CHANNEL_ORDER']
