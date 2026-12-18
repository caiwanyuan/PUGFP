"""Shared eight-method utilities. No fringe or geometry export in this package."""
from pathlib import Path
import json
import numpy as np
from .method_registry import METHODS, canonical_method_id
from .compute_backend import validate_compute_config
from .phase_pipeline import PhaseConfig, reconstruct_phase_maps


def json_value(value):
    if isinstance(value,dict): return {str(k):json_value(v) for k,v in value.items() if not str(k).startswith('_')}
    if isinstance(value,(list,tuple)): return [json_value(v) for v in value]
    if isinstance(value,Path): return str(value)
    if isinstance(value,np.generic): return value.item()
    return value


def write_json(path,value):
    path.write_text(json.dumps(json_value(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def create_arrays(folder,shape,full=False):
    folder.mkdir(parents=True)
    specs={'phase':np.float32,'variance':np.float32,'B':np.float32,'valid':bool}
    if full: specs['midgray_score']=np.float32
    arrays={}
    for key,dtype in specs.items():
        a=np.lib.format.open_memmap(folder/(key+'.npy'),mode='w+',dtype=dtype,shape=shape)
        a[:]=np.inf if key=='variance' else 0
        arrays[key]=a
    return arrays


def finish_arrays(arrays):
    for a in arrays.values(): a.flush()


def release_arrays(arrays):
    for a in arrays.values():
        a.flush()
        if getattr(a,'_mmap',None) is not None: a._mmap.close()


def make_phase_config(cfg):
    return PhaseConfig(periods=tuple(cfg['periods']),n_steps=cfg['n_steps'],b_min=float(cfg['b_min']),
        phase_step_sign=int(cfg['phase_step_sign']),saturation_threshold=cfg['saturation_threshold'],
        coordinate_origin=float(cfg.get('coordinate_origin',0)),projector_span=cfg.get('projector_span'),
        selection_max_unwrap_risk=float(cfg.get('risk_threshold',.001)),
        selection_branch_guard_sigma=float(cfg.get('branch_guard_sigma',3)),
        save_selection_comparisons=False,save_mat=False,save_plots=False)


def validate_experiment_config(cfg):
    cfg['compute'] = validate_compute_config(cfg.get('compute'))
    if cfg['exposure_mode'] != 'dual':
        raise ValueError('Eight-method comparison requires 36 low + 36 high frames; only multiple_exposure uses low frames.')
    defaults = {'analysis_row':None, 'comparison_reference':'multiple_exposure',
        'unwrap_risk_gate':False, 'fusion_gate_sigma':3., 'fusion_gate_max_rad':.25,
        'fusion_preserve_order':True,
        'export_selected_raw':False}
    for key,value in defaults.items(): cfg.setdefault(key,value)
    # The comparison set is fixed in this release. Historical optional methods
    # are not silently run when an older config is reused.
    for key in list(cfg):
        if key == 'enable_joint_consistency' or key.startswith(('joint_','confidence_','cips_quality_')):
            cfg.pop(key)
    cfg['active_methods'] = list(METHODS)
    cfg['comparison_reference'] = canonical_method_id(cfg['comparison_reference'])
    for key in ('fusion_gate_sigma','fusion_gate_max_rad','difference_display_limit_rad'):
        value=cfg.get(key,.1)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
            raise ValueError(key+' must be finite and positive')
    if cfg['fusion_gate_max_rad'] >= np.pi/2: raise ValueError('fusion_gate_max_rad must be less than pi/2')
    for key in ('unwrap_risk_gate','fusion_preserve_order','save_plots','export_selected_raw'):
        if not isinstance(cfg.get(key,True),bool): raise ValueError(key+' must be true/false')
    row=cfg['analysis_row']
    if row is not None and (isinstance(row,bool) or not isinstance(row,int) or not 0<=row<cfg['channel_shape'][0]):
        raise ValueError('analysis_row must be null or a zero-based channel-image row index')


def _store_group(collection,group,item,keys):
    for key in keys:
        if key not in item: continue
        a=np.asarray(item[key]);dtype=np.float32 if a.dtype.kind in 'fc' else a.dtype
        if key not in collection: collection[key]=np.empty((3,)+a.shape,dtype=dtype)
        collection[key][group]=a


def anchor_maps(phase,variance,valid,*,backend=None):
    xp=np if backend is None else backend.xp
    good=valid & xp.isfinite(phase) & xp.isfinite(variance) & (variance>=0)
    ids=xp.argmin(xp.where(good,variance,xp.inf),axis=0)
    p=xp.take_along_axis(phase,ids[None],axis=0)[0]
    v=xp.take_along_axis(variance,ids[None],axis=0)[0]
    ok=good.any(0)
    weights=xp.zeros_like(phase,dtype=np.float32)
    for c in range(4): weights[c]=(ids==c)&ok
    return {'phase':xp.where(ok,p,np.nan),'variance':xp.where(ok,v,np.inf),'valid':ok,
        'weights':weights,'anchor_index':xp.where(ok,ids,255).astype(np.uint8),
        'n_contributors':ok.astype(np.uint8),'effective_channels':ok.astype(np.float32),
        'used_fusion':xp.zeros(ok.shape,bool),'variance_bound':xp.where(ok,v,np.inf),
        'circular_spread':xp.where(ok,0.,np.nan)}


FUSION_KEYS=('phase','variance','valid','weights','anchor_index','n_contributors',
             'effective_channels','used_fusion','variance_bound','circular_spread')


def apply_branch_guard(target,fallback,config,enabled=True):
    """Keep a comparison branch; fallback is NOT independent truth.

    Revert all frequencies together when a previously valid reference branch
    becomes invalid or differs by more than pi. This cannot fix errors already
    present in the reference. Recorded separately from local fit fallback.
    """
    old=reconstruct_phase_maps(fallback['phase'],fallback['variance'],fallback['valid'],config,False)
    new=reconstruct_phase_maps(target['phase'],target['variance'],target['valid'],config,False)
    bad=np.zeros(old['valid_mask'].shape,bool)
    if not enabled: return bad
    bad=old['valid_mask'] & (~new['valid_mask'] |
        (np.abs(new['phase_absolute'].astype(float)-old['phase_absolute'].astype(float))>np.pi))
    for key in FUSION_KEYS:
        if key in target and key in fallback:
            target[key][...,bad]=fallback[key][...,bad]
    return bad


def _save_local_diagnostics(path,item,roi):
    arrays={k:np.asarray(v) for k,v in item.items() if isinstance(v,np.ndarray)}
    for key,flags in item.items():
        if isinstance(flags,dict):
            for flag,value in flags.items(): arrays[key+'_'+flag]=np.asarray(value)
    arrays['roi_union']=roi
    np.savez_compressed(path,**arrays)
