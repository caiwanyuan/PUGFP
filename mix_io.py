"""处理单次 mixed 采集，兼容原工程的 ROI 与已保存结果。"""
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image
from core.dataset_io import load_config, discover_frames
from core.four_method_core import solve_four_methods
from core.method_registry import METHODS
from core.run_comparison import write_json
from plots.weights import choose_row
from core.polarization_layout import ANGLE_DEG_BY_POSITION, PARITIES


def read_json(file):
    return json.loads(Path(file).read_text(encoding='utf-8-sig'))


def read_roi(path, cfg=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'找不到 {path}。可用 select_roi.py 对当前原图重新圈选。')
    meta = path.with_name(path.stem+'_metadata.json')
    if cfg is not None and meta.is_file():
        record = read_json(meta)
        if record.get('experiment_type', 'mixed') not in ('mixed', 'mix'):
            raise ValueError('选择的 ROI 来自另一类实验。')
        if record.get('input_fingerprint', cfg['input_fingerprint']) != cfg['input_fingerprint']:
            raise ValueError('ROI 元数据中的输入指纹与 BMP 序列不一致。')
        if 'mask_sha256' in record and record['mask_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('ROI 掩膜与元数据中的校验值不符。')
    masks = {}
    with np.load(path, allow_pickle=False) as src:
        for key, alias in [('standard_plane','white_block'), ('metal','black_metal')]:
            if key not in src and alias not in src:
                raise ValueError(f'{path} 缺少 {key}。')
            a = src[key if key in src else alias]
            if a.ndim != 2 or not np.isin(a, (0,1,255)).all() or not a.any():
                raise ValueError(f'{key} 应为非空二维二值掩膜。')
            masks[key] = a.astype(bool)
        a,b = masks.values()
        if a.shape != b.shape or (a & b).any():
            raise ValueError('高反射平面与金属的掩膜须同尺寸且互不重叠。')
        if cfg is not None and a.shape != tuple(cfg['channel_shape']):
            raise ValueError("ROI 形状应为 " + str(cfg['channel_shape']))
        masks['union'] = a | b
        if 'union' in src and not np.array_equal(masks['union'], src['union'].astype(bool)):
            raise ValueError('并集掩膜与两个材质区域不一致。')
    return masks


def row_numbers(masks, metal_y, plane_y):
    return {k:choose_row(masks[k], row, k) for k,row in
            [('metal',metal_y),('standard_plane',plane_y)]}


def save_maps(root, name, results, masks, preview, phase_cfg, demo):
    record = root/'_captures'/name
    record.mkdir(parents=True)
    np.save(record/'object_preview.npy', preview, allow_pickle=False)
    np.savez_compressed(record/'roi_masks.npz', **masks)
    write_json(record/'phase_config.json', dict(phase_cfg, synthetic=demo))
    for m in METHODS:
        dest = root/m/name
        dest.mkdir(parents=True)
        keys = ['phase_absolute','variance','valid_mask']
        if m == 'ols_fusion':
            keys.extend(['fusion_weights','fusion_branch_fallback'])
        np.savez_compressed(dest/'phase_results.npz', **{k:results[m][k] for k in keys})


def load_saved(root, name, roi_path=None):
    record = root/'_captures'/name
    paths = [record/'roi_masks.npz', root/'evaluation_rois.npz', root/'ols_fusion'/name/'roi_masks.npz']
    roi = roi_path or next((p for p in paths if p.is_file()), paths[0])
    masks = read_roi(roi)
    config = record/'phase_config.json'
    if config.is_file():
        phase = read_json(config)
    elif (root/'experiment_config_used.json').is_file():
        phase = read_json(root/'experiment_config_used.json')['phase_config']
    else:
        print('未发现周期元数据，按原工程的 24、26、28 px 顺序读取。')
        phase = {}
    if tuple(phase.get('periods', [24,26,28])) != (24,26,28):
        raise ValueError('该结果的周期顺序不同于本实验。')
    preview = None
    if (record/'object_preview.npy').is_file():
        preview = np.load(record/'object_preview.npy', allow_pickle=False)
    elif (record/'object_preview.png').is_file():
        with Image.open(record/'object_preview.png') as img:
            preview = np.array(img.convert('L'))
    results = {}
    for method in METHODS:
        path = root/method/name/'phase_results.npz'
        with np.load(path, allow_pickle=False) as z:
            fields = ['phase_absolute','valid_mask','variance']
            if method == 'ols_fusion':
                fields.append('fusion_weights')
                if 'fusion_branch_fallback' in z:
                    fields.append('fusion_branch_fallback')
            results[method] = {k:z[k] for k in fields}
    return results, masks, preview, phase.get('synthetic', False)


def solve_raw(frames, roi, cfg, output, backend, name, metal_y, plane_y, demo):
    if not frames.is_dir():
        raise FileNotFoundError(f'未找到原始条纹目录 {frames}。实测 CSV 复核用 python run.py。')
    if output == frames or frames in output.parents:
        raise ValueError('结果目录不能放在原始条纹目录中。')
    phase = dict(cfg['phase_config'], compute={'backend':backend})
    settings = dict(phase, dataset_dir=str(frames), roi_file=str(roi), output_dir=str(output/'maps'))
    path = output/'phase_input.json'
    write_json(path, settings)
    parsed = load_config(path)
    paths = discover_frames(parsed)
    masks = read_roi(roi, parsed)
    rows = row_numbers(masks, metal_y, plane_y)
    write_json(output/'input_manifest.json', parsed['manifest'])
    solved = solve_four_methods(parsed, paths, masks['union'], output/'solver')
    write_json(output/'provenance.json', dict(solved['provenance'], synthetic=demo))
    results, preview = solved['results'], solved['object_preview']
    save_maps(output/'maps', name, results, masks, preview, phase, demo)
    return results, masks, preview, rows


def make_demo(folder):
    """生成微型 DoFP 条纹用于程序自测，保留两个不同反射率的 ROI。"""
    rng = np.random.default_rng(2026)
    h,w = 64,100
    y,x = np.indices((h,w), dtype=float)
    plane = (y>=36) & (y<h-3) & (x>=3) & (x<w-3)
    metal = (y>=4) & (y<29) & (x>=14) & (x<w-14)
    root = folder/'synthetic_input'
    frames = root/'bmp'
    frames.mkdir(parents=True)
    roi = root/'mixed.npz'
    np.savez_compressed(roi, standard_plane=plane, metal=metal, union=plane|metal)
    power = np.where(y>=32, 130+275*x/(w-1), 78+18*x/(w-1))
    dolp = np.where(y>=32, .61, .87)
    for e, exposure in enumerate((.35, 1.)):
        for g, period in enumerate((24,26,28)):
            for k in range(12):
                im = np.zeros((2*h,2*w), np.uint8)
                for theta,(r,c) in zip(ANGLE_DEG_BY_POSITION,PARITIES):
                    u = 800-1.25*(x+c/2)+.04*(y+r/2)+np.where(y>=32,0,6.)
                    a = exposure * power * .5 * (1 + dolp*np.cos(np.deg2rad(2*theta)))
                    signal = a * (1+.65*np.cos(2*np.pi*(u/period + k/12)))
                    measured = signal+rng.normal(0,np.sqrt(.35**2+.002*signal))
                    im[r::2,c::2] = np.rint(np.clip(measured,0,255)).astype(np.uint8)
                Image.fromarray(im).save(frames/f'{36*e+12*g+k+1:02d}.bmp')
    return frames, roi
