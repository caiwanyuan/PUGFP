"""Eight exposure/polarization methods using the same quadrature alignment.

Only the dual-exposure I0 baseline uses the low frames. The four-channel
baseline selects one complete high-exposure sequence per frequency; the OLS
methods use all reliable interior observations from each acquired sequence.
One matched pair compares minimum-variance single-channel selection against
circular phase weighting with identical partial-observation candidates.
No sensor intensity is spatially interpolated before eligibility/fitting.
"""
from __future__ import annotations

import csv
import importlib.metadata
import platform
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from .ols_phase import fit_ols_phase
from .compute_backend import resolve_backend
from .compute_timing import ComputeTiming
from .channel_fusion import fuse_phase_channels
from .phase_pipeline import (transport_linear, reconstruct_from_candidates,
    reconstruct_phase_maps, transport_quadratures_to_cell_center, quadratures_to_phase)
from .polarization_layout import LABELS, PARITIES, layout_metadata
from .method_registry import METHOD_LABELS
from .method_registry import BASELINE_SPECS, SELECTION_WEIGHTING_PAIRS, validate_registry
from .run_comparison import (METHODS, FUSION_KEYS, create_arrays, finish_arrays,
    release_arrays, make_phase_config, validate_experiment_config,
    _store_group, anchor_maps, apply_branch_guard, _save_local_diagnostics, write_json)


def _center_fit(fit, indices, shape, parity, output_mask, native_valid, b_min, *, backend=None):
    xp = np if backend is None else backend.xp
    q = xp.full(shape+(2,), np.nan)
    cov = xp.full(shape+(2, 2), np.nan)
    valid = xp.zeros(shape, bool)
    q.reshape(-1, 2)[indices] = fit['beta'][:, 1:3]
    cov.reshape(-1, 2, 2)[indices] = fit['beta_covariance'][:, 1:3, 1:3]
    valid.reshape(-1)[indices] = native_valid
    moved = transport_quadratures_to_cell_center(q, cov, valid, parity, output_mask=output_mask, backend=backend)
    return quadratures_to_phase(moved['quadratures'], moved['covariance'], moved['valid'], b_min=b_min, backend=backend)


def _observation_sources(maps):
    """High-exposure source per frequency BEFORE final unwrapping/risk gates.

    IDs 4,5,6,7 map to native I0,I135,I45,I90. Raw export copies all twelve
    measured DN values from this ONE source at the native cell index. These
    archived samples are not at the interpolated common-grid physical point.
    """
    return np.where(maps['valid'], maps['anchor_index'].astype(np.uint16)+4, 255).astype(np.uint8)


def _reconstruct_maps(maps, pcfg, gate, branch=None, hard_selection=False):
    """Attach transparent diagnostics to the existing reconstruction arithmetic."""
    out = reconstruct_phase_maps(maps['phase'], maps['variance'], maps['valid'], pcfg, gate)
    for key, a in maps.items():
        if key not in ('phase', 'variance', 'valid'):
            out['fusion_used' if key == 'used_fusion' else 'fusion_'+key] = a
    out['fusion_branch_fallback'] = (np.zeros(out['valid_mask'].shape, bool)
                                    if branch is None else branch)
    out['group_observation_valid'] = np.array(maps['valid'], copy=True)
    if hard_selection:
        source = _observation_sources(maps)
        out['observation_source_index'] = source
        out['source_index'] = np.where(out['valid_mask'][None], source, 255).astype(np.uint8)
    return out


def solve_four_methods(cfg, paths, roi_union, work_dir, *, backend=None):
    """Return results/object_preview/channel_stats/provenance for eight methods.

    cfg is validated by dataset_io.load_config. paths contains 72 raw L8 DoFP
    images: low36 then high36. roi_union is on raw 2x2 cell centers. work_dir
    must be new or empty. A fixed two-cell halo supplies interpolation support.
    Returned result arrays remain usable after cache files have been removed.
    """
    backend = resolve_backend(cfg.get('compute')) if backend is None else backend
    started = time.perf_counter()
    try:
        with backend.scope():
            solved = _solve_four_methods(cfg, paths, roi_union, work_dir, backend)
        solved['provenance']['compute'] = backend.metadata()
    finally:
        backend.release_unused()
    solved['provenance']['compute']['phase_core_wall_seconds'] = time.perf_counter()-started
    write_json(Path(work_dir)/'compute_profile.json', {
        'backend':solved['provenance']['compute'],
        'timing':solved['provenance']['compute_timing']})
    return solved


def _solve_four_methods(cfg, paths, roi_union, work_dir, backend):
    validate_registry()
    cfg = dict(cfg)
    validate_experiment_config(cfg)
    shape = tuple(cfg['channel_shape'])
    roi = np.asarray(roi_union)
    if roi.dtype != np.dtype(bool) or roi.ndim != 2 or roi.shape != shape or not roi.any():
        raise ValueError('roi_union must be nonempty bool HxW matching channel_shape')
    roi = roi.copy()
    paths = [Path(p).expanduser().resolve() for p in paths]
    if len(paths) != 72 or len(set(paths)) != 72:
        raise ValueError('Exactly 72 unique raw frames are required: low36 then high36')
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError('Every frame path must exist')
    work = Path(work_dir).expanduser().resolve()
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise FileExistsError('work_dir must be new or empty: '+str(work))
    work.mkdir(parents=True, exist_ok=True)
    diagnostic_dir = work/'ols_fusion_diagnostics'
    diagnostic_dir.mkdir()
    cache = work/'_work'
    indices = np.flatnonzero(binary_dilation(roi, iterations=2))
    xp = backend.xp
    device_indices = backend.asarray(indices)
    device_roi = backend.asarray(roi)
    timer = ComputeTiming(backend)
    print('Phase backend:', backend.name, '| OLS tile:', backend.ols_tile_size, flush=True)
    centered = {}
    fusions, anchors, stats = {}, {}, []
    object_sum = np.zeros(shape)
    lower, upper = float(cfg['lower_threshold']), float(cfg['saturation_threshold'])
    sigma, b_min, sign = cfg.get('noise_sigma_dn'), float(cfg['b_min']), int(cfg['phase_step_sign'])
    try:
        centered = create_arrays(cache/'full_center', (8, 3)+shape, True)
        for group in range(3):
            candidates = {'phase':xp.full((4,)+shape, np.nan),
                          'variance':xp.full((4,)+shape, np.inf),
                          'valid':xp.zeros((4,)+shape, bool)}
            for exposure, offset, base in [('low', 0, 0), ('high', 4, 36)]:
                with timer.stage('read_raw_bmp'):
                    frames = []
                    for path in paths[base+12*group:base+12*(group+1)]:
                        with Image.open(path) as image:
                            if image.mode != 'L' or image.size != (2*shape[1], 2*shape[0]):
                                raise ValueError('Expected matching raw 8-bit monochrome DoFP frames: '+str(path))
                            frames.append(np.asarray(image, dtype=np.uint8).copy())
                    raw = np.stack(frames)
                    del frames
                if exposure == 'high':
                    for r, c in PARITIES:
                        object_sum += raw[:, r::2, c::2].sum(axis=0, dtype=np.float64)
                for channel, parity in enumerate(PARITIES):
                    if exposure == 'low' and channel != 0:
                        continue
                    r, c = parity
                    y = raw[:, r::2, c::2].reshape(12, -1)[:, indices]
                    with timer.stage('ols_fit_including_upload'):
                        fit = fit_ols_phase(backend.asarray(y), sigma=sigma, lower=lower, upper=upper,
                            min_interior=6, b_min=b_min, phase_step_sign=sign,
                            tile_size=backend.ols_tile_size, backend=backend)
                    full_valid = fit['valid'] & (fit['interior_count'] == 12)
                    with timer.stage('quadrature_transport'):
                        full = _center_fit(fit, device_indices, shape, parity, device_roi, full_valid, b_min, backend=backend)
                    cid = offset+channel
                    with timer.stage('baseline_download_and_cache'):
                        for key in ('phase', 'variance', 'B', 'valid'):
                            centered[key][cid, group] = backend.to_host(full[key])
                        score = np.zeros(shape)
                        score.reshape(-1)[indices] = abs((y.min(0).astype(float)+y.max(0).astype(float))/2-(lower+upper)/2)
                        centered['midgray_score'][cid, group] = transport_linear(score, parity)
                    row = {'exposure':exposure, 'group':group+1, 'channel':LABELS[channel],
                           'fit_pixels_with_halo':len(indices), 'full_eligible':int(backend.to_host(full_valid.sum())),
                           'upper_clipped':int((y >= upper).any(0).sum()),
                           'lower_clipped':int((y <= lower).any(0).sum()),
                           'ols_valid':None, 'ols_partial_valid':None}
                    if exposure == 'high':
                        with timer.stage('quadrature_transport'):
                            partial = _center_fit(fit, device_indices, shape, parity, device_roi, fit['valid'], b_min, backend=backend)
                            for key in candidates:
                                candidates[key][channel] = partial[key]
                            del partial
                        row['ols_valid'] = int(backend.to_host(fit['valid'].sum()))
                        row['ols_partial_valid'] = int(backend.to_host((fit['valid'] & (fit['clipped_count'] > 0)).sum()))
                    stats.append(row)
                    print('%s | frequency %d/3 | %s' % (exposure, group+1, LABELS[channel]), flush=True)
                    del fit, full, full_valid, y
                del raw
            with timer.stage('phase_selection_and_weighting'):
                fused = fuse_phase_channels(candidates['phase'], candidates['variance'], candidates['valid'],
                    gate_sigma=cfg['fusion_gate_sigma'], gate_max_rad=cfg['fusion_gate_max_rad'], backend=backend)
                # Keep the original three-argument CPU call for audit hooks.
                chosen = (anchor_maps(candidates['phase'], candidates['variance'], candidates['valid'])
                          if backend.name == 'cpu' else
                          anchor_maps(candidates['phase'], candidates['variance'], candidates['valid'], backend=backend))
            with timer.stage('fusion_download'):
                fused = backend.to_host(fused)
                chosen = backend.to_host(chosen)
            _store_group(fusions, group, fused, FUSION_KEYS)
            _store_group(anchors, group, chosen, FUSION_KEYS)
            _save_local_diagnostics(diagnostic_dir/('group_%02d.npz' % (group+1)), fused, roi)
            del candidates, fused, chosen
        finish_arrays(centered)
        with (work/'channel_observation_metrics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
        pcfg = make_phase_config(cfg)
        gate = cfg['unwrap_risk_gate']
        results = {}
        reconstruction_start = time.perf_counter()
        for name, source_ids, rule in BASELINE_SPECS:
            ids = list(source_ids)
            results[name] = reconstruct_from_candidates(centered, ids, rule, pcfg, gate)
            results[name]['group_observation_valid'] = np.asarray(centered['valid'][ids]).any(axis=0)
        results['ols_select_partial'] = _reconstruct_maps(anchors, pcfg, gate, hard_selection=True)
        branch = apply_branch_guard(fusions, anchors, pcfg, cfg['fusion_preserve_order'])
        results['ols_fusion'] = _reconstruct_maps(fusions, pcfg, gate, branch)
        timer.seconds['cpu_unwrap_and_branch_guard'] = time.perf_counter()-reconstruction_start
        timer.calls['cpu_unwrap_and_branch_guard'] = 1
        for name, arrays in results.items():
            print('Solved:', METHOD_LABELS[name], '| valid ROI pixels:', int(arrays['valid_mask'].sum()), flush=True)
        if tuple(results) != tuple(METHODS):
            raise AssertionError('Method result order differs from method_registry.py')
        provenance = {
            'input_fingerprint':cfg['input_fingerprint'], 'frames':72, 'methods':list(results),
            'method_labels':{name:METHOD_LABELS[name] for name in results},
            'reference_is_ground_truth':False, 'grid':'raw 2x2 cell centers (2*x+0.5,2*y+0.5)',
            'single_exposure_meaning':'one exposure setting, 36 temporal frames, one fixed polarization channel per single-channel method',
            'high_only_input_positions_1based':'37..72; all methods except multiple_exposure',
            'multiple_exposure_input':'low/high I0 only; 72 temporal frames',
            'single_exposure_0°':'Complete high I0 sequences; no partially clipped sample set.',
            'single_exposure_45°':'Complete high I45 sequences; no low frames.',
            'single_exposure_90°':'Complete high I90 sequences; no low frames.',
            'single_exposure_135°':'Complete high I135 sequences; no low frames.',
            'multiple_exposure':'Per-frequency I0 exposure selection nearest midgray, high preferred on ties.',
            'polarization_fusion':'Per-frequency largest-modulation complete high-exposure channel selection.',
            'ols_select_partial':'Per-frequency minimum-phase-variance anchor from exactly the partial-OLS candidates used by ols_fusion; no phase weighting.',
            'ols':'Interior-only ordinary least squares; minimum6; inverse-variance circular fusion after phase-consistency gating.',
            'selection_weighting_pairs': [dict(condition=condition, selection=selection, weighted=weighted)
                for condition, selection, weighted in SELECTION_WEIGHTING_PAIRS],
            'selection_scope':'One polarization source for all 12 steps of each frequency; different frequencies may select different sources.',
            'raw_selected_sequence_grid':'Native source sampling sites. Archived measured DN sequences are not phase-derived BMPs and are not common-grid intensity samples.',
            'selection_grid':'Selection compares common-grid propagated phase variances; measured source sequences are retained separately for provenance.',
            'noise':'supplied sigma covariance' if sigma is not None else 'interior residual proxy; may include model mismatch and selection bias',
            'all_methods_grid_transport':'same bilinear canonical quadratures and conservative covariance bound sum(lambda*Cov)',
            'uncertainty':'conditional local covariance; excludes calibration, model mismatch, adaptive selection and integer-order errors',
            'branch_guard':'OLS reverts to its minimum-variance channel anchor on branch disagreement; inherits anchor errors',
            'object_preview':'high-exposure 36-frame/four-site average; display only, not an independent photograph',
            'fusion_preserve_order':cfg['fusion_preserve_order'], 'unwrap_risk_gate_all_methods':gate,
            'polarization_layout':layout_metadata(), 'python':platform.python_version(),
            'packages':{x:importlib.metadata.version(x) for x in ('numpy','Pillow','scipy','matplotlib')},
            'compute_timing':timer.report(),
        }
        return {'results':results, 'object_preview':(object_sum/(36*4)).astype(np.float32),
                'channel_stats':stats, 'provenance':provenance}
    finally:
        if centered:
            release_arrays(centered)
        if not cfg.get('keep_cache', False) and cache.exists():
            shutil.rmtree(cache)


__all__ = ['solve_four_methods']
