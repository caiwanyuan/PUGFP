"""Interior-observation ordinary least-squares sinusoid estimation.

Saturated values are excluded, never interpreted as measured latent intensity.
The covariance is a fixed-mask local propagation model. Selecting samples by
their observed values can introduce truncation bias near the acquisition limits;
the residual noise estimate is a proxy, not an independent sensor calibration.
Even if per-step sigma is supplied, coefficients remain OLS and the covariance
uses the heteroscedastic sandwich expression; no implicit WLS is performed.
"""
from __future__ import annotations

import numpy as np

TAU = 2 * np.pi


def phase_design(n_steps, phase_step_sign=1):
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)) or n_steps < 4:
        raise ValueError('n_steps must be an integer >=4')
    if isinstance(phase_step_sign, bool) or phase_step_sign not in (-1, 1):
        raise ValueError('phase_step_sign must be +1 or -1')
    delta = phase_step_sign * TAU * np.arange(n_steps) / n_steps
    return np.column_stack((np.ones(n_steps), np.cos(delta), np.sin(delta)))


def _sigma_view(sigma, n_steps, shape):
    if sigma is None:
        return None
    a = np.asarray(sigma, dtype=np.float64)
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('sigma must be finite and positive')
    if a.ndim == 0:
        return np.broadcast_to(a, (n_steps, int(np.prod(shape))))
    if a.shape == shape:
        return np.broadcast_to(a.reshape(1, -1), (n_steps, a.size))
    if a.shape == (n_steps,) + shape:
        return a.reshape(n_steps, -1)
    raise ValueError('sigma must be scalar, image-shaped, or (N,)+image_shape')


def _fit_ols_phase_cpu(images, sigma=None, *, lower=0., upper=255., min_interior=6,
                  b_min=2., tile_size=8192, max_design_condition=1e6,
                  noise_floor_variance=1./12., phase_step_sign=1):
    """Fit A+C*cos(delta)+D*sin(delta); canonical phase=atan2(-D,C).

    Accepts (N,P) or (N,H,W). Output arrays preserve the trailing shape.
    Unsupported pixels have NaN phase/coefficients and infinite phase variance.
    Covariance excludes uncertainty of the noise proxy, data selection, model
    mismatch, spatial transport, calibration and integer fringe order.
    """
    images = np.asarray(images)
    if images.ndim not in (2, 3):
        raise ValueError('images must have shape (N,P) or (N,H,W)')
    n_steps, shape = images.shape[0], images.shape[1:]
    x = phase_design(n_steps, phase_step_sign)
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError('lower must be smaller than upper and both finite')
    if isinstance(min_interior, bool) or not isinstance(min_interior, (int, np.integer)) or not 4 <= min_interior <= n_steps:
        raise ValueError('min_interior must be an integer in [4,N]')
    if isinstance(tile_size, bool) or not isinstance(tile_size, (int, np.integer)) or tile_size < 1:
        raise ValueError('tile_size must be a positive integer')
    if not np.isfinite(max_design_condition) or max_design_condition <= 1:
        raise ValueError('max_design_condition must be finite and >1')
    if not np.isfinite(noise_floor_variance) or noise_floor_variance <= 0:
        raise ValueError('noise_floor_variance must be finite and positive')
    if not np.isfinite(b_min) or b_min < 0:
        raise ValueError('b_min must be finite and nonnegative')
    values = images.reshape(n_steps, -1)
    n_pixels = values.shape[1]
    supplied = _sigma_view(sigma, n_steps, shape)
    out = {k: np.full(n_pixels, np.nan, dtype=np.float64)
           for k in ('phase', 'A', 'B', 'fit_resid', 'noise_sigma_proxy', 'design_condition')}
    out['phase_variance_proxy'] = np.full(n_pixels, np.inf)
    out['beta'] = np.full((n_pixels, 3), np.nan)
    out['beta_covariance'] = np.full((n_pixels, 3, 3), np.nan)
    out['valid'] = np.zeros(n_pixels, bool)
    out['supported'] = np.zeros(n_pixels, bool)
    out['interior_count'] = np.zeros(n_pixels, np.int16)
    out['clipped_count'] = np.zeros(n_pixels, np.int16)
    for start in range(0, n_pixels, tile_size):
        stop = min(start + tile_size, n_pixels)
        y = np.asarray(values[:, start:stop], dtype=np.float64)
        finite = np.isfinite(y).all(axis=0)
        inside = (y > lower) & (y < upper) & np.isfinite(y)
        count = inside.sum(0)
        gram = np.einsum('kp,ki,kj->pij', inside.astype(float), x, x, optimize=True)
        eig = np.linalg.eigvalsh(gram)
        cond = np.full(len(count), np.inf)
        np.divide(eig[:, -1], eig[:, 0], out=cond, where=eig[:, 0] > 1e-12)
        supported = finite & (count >= min_interior) & (cond <= max_design_condition)
        out['interior_count'][start:stop] = count
        out['clipped_count'][start:stop] = n_steps-count
        out['design_condition'][start:stop] = cond
        out['supported'][start:stop] = supported
        ids = np.flatnonzero(supported)
        if not len(ids):
            continue
        yy, mask = y[:, ids], inside[:, ids]
        inverse = np.linalg.inv(gram[ids])
        rhs = (yy*mask).T @ x
        beta = np.einsum('pij,pj->pi', inverse, rhs)
        residual = yy-x @ beta.T
        sse = np.sum(residual**2*mask, axis=0)
        proxy_var = np.maximum(sse/(count[ids]-3), noise_floor_variance)
        if supplied is None:
            covariance = inverse*proxy_var[:, None, None]
        else:
            sample_var = supplied[:, start:stop][:, ids]**2
            middle = np.einsum('kp,ki,kj->pij', sample_var*mask, x, x, optimize=True)
            covariance = inverse @ middle @ inverse
        amplitude = np.hypot(beta[:, 1], beta[:, 2])
        good = np.isfinite(beta).all(1) & np.isfinite(covariance).all(axis=(1, 2)) & (amplitude > b_min)
        phase = np.mod(np.arctan2(-beta[:, 2], beta[:, 1]), TAU)
        grad = np.zeros_like(beta)
        grad[good, 1] = beta[good, 2]/amplitude[good]**2
        grad[good, 2] = -beta[good, 1]/amplitude[good]**2
        variance = np.einsum('pi,pij,pj->p', grad, covariance, grad)
        good &= np.isfinite(variance) & (variance >= -1e-12)
        target = start+ids
        out['beta'][target] = beta
        out['beta_covariance'][target] = covariance
        out['A'][target], out['B'][target] = beta[:, 0], amplitude
        out['fit_resid'][target] = np.sqrt(sse/count[ids])
        out['noise_sigma_proxy'][target] = np.sqrt(proxy_var)
        out['valid'][target] = good
        out['phase'][target] = np.where(good, phase, np.nan)
        out['phase_variance_proxy'][target] = np.where(good, np.maximum(variance, 0.), np.inf)
    for key, a in out.items():
        tail = (3,) if key == 'beta' else (3, 3) if key == 'beta_covariance' else ()
        out[key] = a.reshape(shape+tail)
    return out


def _sigma_view_cuda(sigma, n_steps, shape, xp):
    if sigma is None:
        return None
    a = xp.asarray(sigma, dtype=xp.float64)
    if not bool(xp.isfinite(a).all().item()) or bool(xp.any(a <= 0).item()):
        raise ValueError('sigma must be finite and positive')
    if a.ndim == 0:
        return xp.broadcast_to(a, (n_steps, int(np.prod(shape))))
    if a.shape == shape:
        return xp.broadcast_to(a.reshape(1, -1), (n_steps, a.size))
    if a.shape == (n_steps,) + shape:
        return a.reshape(n_steps, -1)
    raise ValueError('sigma must be scalar, image-shaped, or (N,)+image_shape')


def _fit_ols_phase_cuda(images, sigma=None, *, backend, lower=0., upper=255.,
                        min_interior=6, b_min=2., tile_size=8192,
                        max_design_condition=1e6, noise_floor_variance=1./12.,
                        phase_step_sign=1):
    """Resident float64 CuPy implementation of the same fixed-mask OLS model."""
    xp = backend.xp
    images = xp.asarray(images)
    if images.ndim not in (2, 3):
        raise ValueError('images must have shape (N,P) or (N,H,W)')
    n_steps, shape = images.shape[0], images.shape[1:]
    # Transfer the identical host design so trigonometric library differences
    # do not alter the nominal phase steps before the numerical solve.
    x = xp.asarray(phase_design(n_steps, phase_step_sign))
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError('lower must be smaller than upper and both finite')
    if isinstance(min_interior, bool) or not isinstance(min_interior, (int, np.integer)) or not 4 <= min_interior <= n_steps:
        raise ValueError('min_interior must be an integer in [4,N]')
    if isinstance(tile_size, bool) or not isinstance(tile_size, (int, np.integer)) or tile_size < 1:
        raise ValueError('tile_size must be a positive integer')
    if not np.isfinite(max_design_condition) or max_design_condition <= 1:
        raise ValueError('max_design_condition must be finite and >1')
    if not np.isfinite(noise_floor_variance) or noise_floor_variance <= 0:
        raise ValueError('noise_floor_variance must be finite and positive')
    if not np.isfinite(b_min) or b_min < 0:
        raise ValueError('b_min must be finite and nonnegative')
    values = images.reshape(n_steps, -1)
    n_pixels = values.shape[1]
    supplied = _sigma_view_cuda(sigma, n_steps, shape, xp)
    out = {k: xp.full(n_pixels, xp.nan, dtype=xp.float64)
           for k in ('phase', 'A', 'B', 'fit_resid', 'noise_sigma_proxy', 'design_condition')}
    out['phase_variance_proxy'] = xp.full(n_pixels, xp.inf)
    out['beta'] = xp.full((n_pixels, 3), xp.nan)
    out['beta_covariance'] = xp.full((n_pixels, 3, 3), xp.nan)
    out['valid'] = xp.zeros(n_pixels, bool)
    out['supported'] = xp.zeros(n_pixels, bool)
    out['interior_count'] = xp.zeros(n_pixels, xp.int16)
    out['clipped_count'] = xp.zeros(n_pixels, xp.int16)
    for start in range(0, n_pixels, tile_size):
        stop = min(start + tile_size, n_pixels)
        y = xp.asarray(values[:, start:stop], dtype=xp.float64)
        finite = xp.isfinite(y).all(axis=0)
        inside = (y > lower) & (y < upper) & xp.isfinite(y)
        count = inside.sum(0)
        gram = xp.einsum('kp,ki,kj->pij', inside.astype(xp.float64), x, x)
        eig = xp.linalg.eigvalsh(gram)
        safe_smallest = xp.where(eig[:, 0] > 1e-12, eig[:, 0], 1.)
        cond = xp.where(eig[:, 0] > 1e-12, eig[:, -1]/safe_smallest, xp.inf)
        supported = finite & (count >= min_interior) & (cond <= max_design_condition)
        out['interior_count'][start:stop] = count
        out['clipped_count'][start:stop] = n_steps-count
        out['design_condition'][start:stop] = cond
        out['supported'][start:stop] = supported
        ids = xp.flatnonzero(supported)
        if not len(ids):
            continue
        yy, mask = y[:, ids], inside[:, ids]
        inverse = xp.linalg.inv(gram[ids])
        rhs = (yy*mask).T @ x
        beta = xp.einsum('pij,pj->pi', inverse, rhs)
        residual = yy-x @ beta.T
        sse = xp.sum(residual**2*mask, axis=0)
        proxy_var = xp.maximum(sse/(count[ids]-3), noise_floor_variance)
        if supplied is None:
            covariance = inverse*proxy_var[:, None, None]
        else:
            sample_var = supplied[:, start:stop][:, ids]**2
            middle = xp.einsum('kp,ki,kj->pij', sample_var*mask, x, x)
            covariance = inverse @ middle @ inverse
        amplitude = xp.hypot(beta[:, 1], beta[:, 2])
        good = xp.isfinite(beta).all(1) & xp.isfinite(covariance).all(axis=(1, 2)) & (amplitude > b_min)
        phase = xp.mod(xp.arctan2(-beta[:, 2], beta[:, 1]), TAU)
        grad = xp.zeros_like(beta)
        grad[good, 1] = beta[good, 2]/amplitude[good]**2
        grad[good, 2] = -beta[good, 1]/amplitude[good]**2
        variance = xp.einsum('pi,pij,pj->p', grad, covariance, grad)
        good &= xp.isfinite(variance) & (variance >= -1e-12)
        target = start+ids
        out['beta'][target] = beta
        out['beta_covariance'][target] = covariance
        out['A'][target], out['B'][target] = beta[:, 0], amplitude
        out['fit_resid'][target] = xp.sqrt(sse/count[ids])
        out['noise_sigma_proxy'][target] = xp.sqrt(proxy_var)
        out['valid'][target] = good
        out['phase'][target] = xp.where(good, phase, xp.nan)
        out['phase_variance_proxy'][target] = xp.where(good, xp.maximum(variance, 0.), xp.inf)
    for key, a in out.items():
        tail = (3,) if key == 'beta' else (3, 3) if key == 'beta_covariance' else ()
        out[key] = a.reshape(shape+tail)
    return out


def fit_ols_phase(images, sigma=None, *, lower=0., upper=255., min_interior=6,
                  b_min=2., tile_size=8192, max_design_condition=1e6,
                  noise_floor_variance=1./12., phase_step_sign=1, backend=None):
    """Fit the unchanged OLS model on CPU (default) or a resident CuPy backend.

    Float64 phase/variance arithmetic, acceptance thresholds, fixed-mask model
    and covariance definitions are identical across backends. Floating-point
    libraries need not be bitwise identical; compare saved results with the
    provided GPU equivalence checks before using CUDA results for a study.
    """
    options = dict(lower=lower, upper=upper, min_interior=min_interior,
                   b_min=b_min, tile_size=tile_size,
                   max_design_condition=max_design_condition,
                   noise_floor_variance=noise_floor_variance,
                   phase_step_sign=phase_step_sign)
    if backend is None or backend.name == 'cpu':
        return _fit_ols_phase_cpu(images, sigma=sigma, **options)
    if backend.name != 'cuda':
        raise ValueError('backend must be a cpu or cuda ComputeBackend instance')
    with backend.scope():
        return _fit_ols_phase_cuda(images, sigma=sigma, backend=backend, **options)


__all__ = ['fit_ols_phase', 'phase_design']
