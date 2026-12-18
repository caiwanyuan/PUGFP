"""固定 ROI 下的相位与预测标准差剖面。"""
import numpy as np
from .method_registry import METHODS as METHOD_ORDER


def _cfg(cfg, key, default=None):
    """Top-level plotting options override options nested in plotting/phase_config."""
    if key in cfg:
        return cfg[key]
    if isinstance(cfg.get('plotting'), dict) and key in cfg['plotting']:
        return cfg['plotting'][key]
    if isinstance(cfg.get('phase_config'), dict) and key in cfg['phase_config']:
        return cfg['phase_config'][key]
    return default


def finite_limits(arrays, default=(0., 1.)):
    low, high = np.inf, -np.inf
    for array in arrays:
        a = np.asarray(array)
        good = np.isfinite(a)
        if good.any():
            low = min(low, float(a[good].min()))
            high = max(high, float(a[good].max()))
    if not np.isfinite(low + high):
        return tuple(map(float, default))
    if high <= low:
        margin = max(abs(low) * 1e-6, 1e-6)
        low, high = low - margin, high + margin
    return low, high


def select_standard_row(rois, requested=None):
    """The line is chosen from the fixed ROI, independently of all valid masks."""
    key = next((k for k in ('standard_plane', 'white_block') if k in rois), None)
    if key is None:
        return None, None
    mask = np.asarray(rois[key], bool)
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return None, mask
    if requested is not None:
        if isinstance(requested, bool) or not isinstance(requested, (int, np.integer)):
            raise ValueError('analysis_row must be an integer or null')
        if not 0 <= requested < len(mask) or not mask[requested].any():
            raise ValueError('analysis_row must intersect the standard-plane ROI')
        return int(requested), mask
    middle = (int(rows[0]) + int(rows[-1])) // 2
    return int(rows[np.argmin(abs(rows-middle))]), mask


def phase_line_data(results, rois, cfg):
    row, standard = select_standard_row(rois, _cfg(cfg, 'analysis_row'))
    if row is None:
        return None
    periods = np.asarray(_cfg(cfg, 'periods', [24., 26., 28.]), float)
    reference_group = int(np.argmin(periods))
    baseline = 'multiple_exposure'
    base = results.get(baseline)
    shape = standard.shape
    out = {'row': row, 'roi': standard[row].copy(),
           'x': np.arange(shape[1]), 'baseline': baseline, 'methods': {}}
    for method in METHOD_ORDER:
        if method not in results:
            continue
        result = results[method]
        p = np.asarray(result['phase_absolute'], float)
        valid = np.asarray(result['valid_mask'], bool) & np.isfinite(p)
        good = standard[row] & valid[row]
        phase = np.where(good, p[row], np.nan)
        sigma = np.full(shape[1], np.nan)
        if 'variance' in result:
            v = np.asarray(result['variance'], float)
            if v.shape != (3,) + shape:
                raise ValueError('variance must have shape (3,H,W)')
            g = good & np.isfinite(v[reference_group, row]) & (v[reference_group, row] >= 0)
            sigma[g] = np.sqrt(v[reference_group, row, g])
        difference = np.full(shape[1], np.nan)
        if base is not None:
            bp = np.asarray(base['phase_absolute'], float)[row]
            bg = np.asarray(base['valid_mask'], bool)[row] & np.isfinite(bp)
            both = good & bg
            difference[both] = phase[both] - bp[both]
        out['methods'][method] = {'phase_rad': phase, 'predicted_sigma_rad': sigma,
                                   'difference_rad': difference, 'valid': good}
    return out
