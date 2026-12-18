"""Phase reconstruction and quadrature alignment on the common DoFP grid."""
import numpy as np
from .polar_hdr_compare import PhaseConfig, period_information, unwrap_three_frequency, unwrap_risk_diagnostics

TAU = 2 * np.pi


def reconstruct_phase_maps(wrapped, variance, group_valid, config, gate=False):
    """Unwrap three center-grid fused phase estimates, without a fictitious source ID.

    Variance is conditional on the correct integer order. Unwrap risk is only
    a diagnostic proxy. No phase is imputed where the fused estimate was invalid.
    """
    wrapped, variance = np.asarray(wrapped), np.asarray(variance)
    group_valid = np.array(group_valid, dtype=bool, copy=True)
    if wrapped.ndim != 3 or wrapped.shape[0] != 3 or variance.shape != wrapped.shape or group_valid.shape != wrapped.shape:
        raise ValueError('Fused phase/variance/valid must have equal (3,H,W) shape')
    group_valid &= np.isfinite(wrapped) & np.isfinite(variance) & (variance >= 0)
    safe = np.where(group_valid, wrapped, 0.)
    var = np.where(group_valid, variance, np.inf)
    unwrapped = unwrap_three_frequency(safe, config)
    info = period_information(config)
    span = info['T123'] if config.projector_span is None else config.projector_span
    valid = group_valid.all(0)
    coordinate = unwrapped['projector_coordinate']
    valid &= (coordinate >= config.coordinate_origin) & (coordinate < config.coordinate_origin + span)
    before = valid.copy()
    risk = unwrap_risk_diagnostics(var, safe, config)
    if gate:
        valid &= risk['risk_pass']
    if config.max_phase_residual_rad is not None:
        valid &= unwrapped['phase_residual_rad'] <= config.max_phase_residual_rad
    return {'phase_absolute': np.where(valid, unwrapped['phase_absolute'], np.nan).astype(np.float32),
            'valid_mask': valid, 'wrapped': safe.astype(np.float32),
            'variance': np.where(valid[None], var, np.inf).astype(np.float32),
            'phase_residual_rad': np.where(valid, unwrapped['phase_residual_rad'], np.nan).astype(np.float32),
            'unwrap_risk_proxy': risk['unwrap_risk'].astype(np.float32),
            'valid_before_gate': before, 'gate_rejected_mask': before & ~valid}


def _neighbors(shape, parity, *, backend=None):
    xp = np if backend is None else backend.xp
    h, w = shape
    row, col = parity
    if row not in (0, 1) or col not in (0, 1):
        raise ValueError('parity must be a raw row/column parity pair')
    fy, fx = (.5 - row) / 2, (.5 - col) / 2
    iy, ix = int(np.floor(fy)), int(np.floor(fx))
    ay, ax = fy - iy, fx - ix
    yy, xx = xp.indices(shape)
    interior = xp.ones(shape, bool)
    neighbors = []
    for dy, dx, weight in ((iy, ix, (1-ay)*(1-ax)), (iy, ix+1, (1-ay)*ax),
                           (iy+1, ix, ay*(1-ax)), (iy+1, ix+1, ay*ax)):
        interior &= (yy+dy >= 0) & (yy+dy < h) & (xx+dx >= 0) & (xx+dx < w)
        neighbors.append((xp.clip(yy+dy, 0, h-1), xp.clip(xx+dx, 0, w-1), weight))
    return interior, neighbors


def transport_linear(values, parity, *, backend=None):
    """Transport a scalar map, retaining arrays on the selected backend."""
    xp = np if backend is None else backend.xp
    values = xp.asarray(values)
    _, neighbors = _neighbors(values.shape, parity, backend=backend)
    result = xp.zeros(values.shape, xp.float64)
    for yy, xx, weight in neighbors:
        result += weight * values[yy, xx]
    return result


def _covariance_minimum_eigenvalue(covariance, *, backend=None):
    """Smallest eigenvalue of symmetrized 2x2 covariances with bounded CUDA work.

    CUDA batched eigensolvers can require substantially more workspace than
    their input matrices. The native OLS tile does not limit this full-grid
    check: flatten the image axes and submit at most 8192 matrices per call.
    Preserve the existing solver, symmetrization and float64 precision without
    changing the numerical PSD criterion. The NumPy
    path retains its original whole-array expression and arithmetic.
    """
    xp = np if backend is None else backend.xp
    if xp is np:
        return np.linalg.eigvalsh(.5*(covariance+np.swapaxes(covariance, -1, -2)))[..., 0]
    shape = covariance.shape[:-2]
    flat = covariance.reshape(-1, 2, 2)
    minimum = xp.empty(flat.shape[0], dtype=covariance.dtype)
    # Cap the eigenproblem independently of the larger OLS batch selected for
    # throughput. A smaller user OLS batch is honored as well.
    batch_size = min(int(backend.ols_tile_size), 8192)
    for start in range(0, flat.shape[0], batch_size):
        stop = min(start+batch_size, flat.shape[0])
        matrices = flat[start:stop]
        symmetric = .5*(matrices+xp.swapaxes(matrices, -1, -2))
        minimum[start:stop] = xp.linalg.eigvalsh(symmetric)[:, 0]
    return minimum.reshape(shape)


def quadratures_to_phase(quadratures, covariance, valid=None, b_min=0.0, *, backend=None):
    """Convert canonical (C,D) to phase and a conditional covariance proxy.

    C=B*cos(phi), D=-B*sin(phi), independent of phase-step direction because
    the fit's design matrix already contains that direction. The covariance
    includes the C/D cross term. No phase is returned for absent support or
    zero/insufficient modulation. This transformation does not unwrap phase.
    """
    xp = np if backend is None else backend.xp
    q = xp.asarray(quadratures, dtype=xp.float64)
    cov = xp.asarray(covariance, dtype=xp.float64)
    if q.ndim < 2 or q.shape[-1] != 2 or cov.shape != q.shape[:-1]+(2, 2):
        raise ValueError('quadratures/covariance must have shapes (...,2)/(...,2,2)')
    if not np.isfinite(b_min) or b_min < 0:
        raise ValueError('b_min must be finite and nonnegative')
    mask = xp.ones(q.shape[:-1], bool) if valid is None else xp.asarray(valid, bool).copy()
    if mask.shape != q.shape[:-1]:
        raise ValueError('valid shape must match quadrature image shape')
    finite = xp.isfinite(q).all(-1) & xp.isfinite(cov).all(axis=(-2, -1))
    safe_cov = xp.where(finite[..., None, None], cov, xp.eye(2))
    symmetry = xp.max(abs(safe_cov-xp.swapaxes(safe_cov, -1, -2)), axis=(-2, -1))
    cov_scale = xp.maximum(xp.max(abs(safe_cov), axis=(-2, -1)), 1.)
    minimum_eigenvalue = _covariance_minimum_eigenvalue(safe_cov, backend=backend)
    amplitude = xp.hypot(q[..., 0], q[..., 1])
    mask &= finite & (symmetry <= 1e-10*cov_scale) & (minimum_eigenvalue >= -1e-12*cov_scale)
    mask &= amplitude > b_min
    b2 = xp.where(mask, amplitude**2, 1.)
    grad = xp.stack((xp.where(mask, q[..., 1], 0.)/b2,
                     -xp.where(mask, q[..., 0], 0.)/b2), axis=-1)
    variance = xp.einsum('...i,...ij,...j->...', grad, safe_cov, grad, optimize=(xp is np))
    mask &= xp.isfinite(variance) & (variance >= -1e-12)
    phase = xp.mod(xp.arctan2(-q[..., 1], q[..., 0]), TAU)
    return {'phase': xp.where(mask, phase, xp.nan),
            'variance': xp.where(mask, xp.maximum(variance, 0.), xp.inf),
            'B': amplitude, 'valid': mask}


def transport_quadratures_to_cell_center(quadratures, covariance, valid,
                                         parity, output_mask=None, *, backend=None):
    """Bilinearly move fitted quadratures and covariance to raw cell centers.

    All four native support pixels must be valid, finite, and have a positive
    semidefinite 2x2 covariance. The primary ``covariance`` is sum(w*Cov), a
    conservative matrix upper bound for unknown spatial error correlations
    (nonnegative weights sum to one). ``covariance_independent`` is the smaller
    sum(w**2*Cov) expression under independent native pixel noise. Neither
    includes interpolation/model bias or correlations between angle channels.

    Interpolating quadratures can attenuate modulation and introduce finite-
    slope interpolation bias; the current eight-method runner applies this same
    operation to every baseline and the OLS fusion branch. Older unit-phasor
    helper functions are retained only for backward compatibility.
    """
    xp = np if backend is None else backend.xp
    q = xp.asarray(quadratures, dtype=xp.float64)
    cov = xp.asarray(covariance, dtype=xp.float64)
    mask = xp.asarray(valid, dtype=bool)
    if q.ndim != 3 or q.shape[-1] != 2 or cov.shape != q.shape[:2]+(2, 2) or mask.shape != q.shape[:2]:
        raise ValueError('Expected quadratures (H,W,2), covariance (H,W,2,2), valid (H,W)')
    shape = mask.shape
    finite = xp.isfinite(q).all(-1) & xp.isfinite(cov).all(axis=(-2, -1))
    safe_cov = xp.where(finite[..., None, None], cov, xp.eye(2))
    symmetry = xp.max(abs(safe_cov-xp.swapaxes(safe_cov, -1, -2)), axis=(-2, -1))
    scale = xp.maximum(xp.max(abs(safe_cov), axis=(-2, -1)), 1.)
    minimum_eigenvalue = _covariance_minimum_eigenvalue(safe_cov, backend=backend)
    supported = mask & finite & (symmetry <= 1e-10*scale) & (minimum_eigenvalue >= -1e-12*scale)
    accepted, neighbors = _neighbors(shape, parity, backend=backend)
    if output_mask is not None:
        output_mask = xp.asarray(output_mask, dtype=bool)
        if output_mask.shape != shape:
            raise ValueError('output_mask shape mismatch')
        accepted &= output_mask
    safe_q = xp.where(supported[..., None], q, 0.)
    safe_cov = xp.where(supported[..., None, None], cov, 0.)
    result = xp.zeros(shape+(2,))
    bound = xp.zeros(shape+(2, 2))
    independent = xp.zeros(shape+(2, 2))
    for yy, xx, weight in neighbors:
        accepted &= supported[yy, xx]
        result += weight*safe_q[yy, xx]
        bound += weight*safe_cov[yy, xx]
        independent += weight**2*safe_cov[yy, xx]
    return {'quadratures': xp.where(accepted[..., None], result, xp.nan),
            'covariance': xp.where(accepted[..., None, None], bound, xp.nan),
            'covariance_independent': xp.where(accepted[..., None, None], independent, xp.nan),
            'valid': accepted}


def reconstruct_from_candidates(candidates, ids, rule, config, gate=False):
    ids_input = np.asarray(ids)
    if ids_input.ndim != 1 or not ids_input.size or not np.issubdtype(ids_input.dtype, np.integer):
        raise ValueError('Candidate IDs must be a nonempty 1D integer list')
    ids = ids_input.astype(int)
    if np.any(ids < 0) or np.any(ids >= len(candidates['valid'])) or np.any(ids >= 255) or len(np.unique(ids)) != len(ids):
        raise ValueError('Candidate IDs must be unique and within the candidate array')
    good = np.asarray(candidates['valid'][ids], dtype=bool)
    if rule == 'maxmod':
        score = -np.asarray(candidates['B'][ids])
    elif rule == 'minvar':
        score = np.asarray(candidates['variance'][ids])
    elif rule == 'midgray':
        score = np.asarray(candidates['midgray_score'][ids])
    else:
        raise ValueError('Unknown selection rule: ' + str(rule))
    good &= np.isfinite(score) & np.isfinite(candidates['phase'][ids])
    good &= np.isfinite(candidates['variance'][ids]) & (candidates['variance'][ids] >= 0)
    good &= np.isfinite(candidates['B'][ids])
    choose = np.argmin(np.where(good, score, np.inf), axis=0)
    source = ids[choose].astype(np.uint8)
    source[~good.any(axis=0)] = 255
    shape = source.shape
    wrapped = np.zeros(shape, np.float64)
    variance = np.full(shape, np.inf, np.float64)
    for candidate in ids:
        for frequency in range(3):
            q = source[frequency] == candidate
            wrapped[frequency, q] = candidates['phase'][candidate, frequency][q]
            variance[frequency, q] = candidates['variance'][candidate, frequency][q]
    unwrapped = unwrap_three_frequency(wrapped, config)
    info = period_information(config)
    span = info['T123'] if config.projector_span is None else config.projector_span
    valid = (source != 255).all(axis=0)
    valid &= (unwrapped['projector_coordinate'] >= config.coordinate_origin)
    valid &= (unwrapped['projector_coordinate'] < config.coordinate_origin + span)
    before_gate = valid.copy()
    risk = unwrap_risk_diagnostics(variance, wrapped, config)
    if gate:
        valid &= risk['risk_pass']
    if config.max_phase_residual_rad is not None:
        valid &= unwrapped['phase_residual_rad'] <= config.max_phase_residual_rad
    return {'phase_absolute': np.where(valid, unwrapped['phase_absolute'], np.nan).astype(np.float32),
            'valid_mask': valid, 'wrapped': wrapped.astype(np.float32),
            'variance': np.where(valid[None], variance, np.inf).astype(np.float32),
            'source_index': np.where(valid[None], source, 255).astype(np.uint8),
            'phase_residual_rad': np.where(valid, unwrapped['phase_residual_rad'], np.nan).astype(np.float32),
            'unwrap_risk_proxy': risk['unwrap_risk'].astype(np.float32),
            'valid_before_gate': before_gate,
            'gate_rejected_mask': before_gate & ~valid}
