"""实测剖面复核、分区覆盖率、整片 ROI 权重统计及图表导出。"""
from pathlib import Path
import csv
import json
from types import SimpleNamespace

import numpy as np
from core.method_registry import METHODS
from core.channel_fusion import fuse_phase_channels
from core.profiles import phase_line_data
from plots.figures import draw_profiles, draw_phase_maps
from plots import weights, sigma

ROOT = Path(__file__).resolve().parent
REGIONS = ('standard_plane', 'metal', 'union')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_coverage(counts, folder, compare_paper=False):
    """每个 ROI 使用其全部像素为分母，两种材质合计使用像素数加权。"""
    lookup = {(r['method'], r['roi']):r for r in counts}
    if len(lookup) != len(counts):
        raise ValueError('每种方法每个 ROI 应恰有一条记录。')
    table = []
    for m in METHODS:
        values = {}
        for k in REGIONS:
            r = lookup[m, k]
            n, v = int(r['roi_pixels']), int(r['phase_valid_pixels'])
            if not 0 <= v <= n or not n:
                raise ValueError(f'像素数异常 {m}/{k}')
            if n != int(lookup[METHODS[0], k]['roi_pixels']):
                raise ValueError(f'{k} 的分母不一致。')
            values[k] = v * 100 / n
        for key in ('phase_valid_pixels', 'roi_pixels'):
            if int(lookup[m, 'union'][key]) != sum(int(lookup[m, k][key]) for k in REGIONS[:2]):
                raise ValueError(f'{m} 两个区域计数与并集不一致。')
        table.append(dict(method=m, **{k:f'{v:.6f}' for k, v in values.items()}))
    write_csv(folder/'Table2_from_counts_pct.csv', table)
    print('按分区像素计数重算，PUGPF 合计覆盖率为', table[-1]['union'] + '%')
    if compare_paper:
        paper = {r['method']:r for r in read_csv(ROOT/'reference/Table2_paper_pct.csv')}
        labels = {r['method']:r for r in read_csv(ROOT/'reference/Fig5_labels_pct.csv')}
        audit = []
        for r in table:
            m = r['method']
            for k in REGIONS:
                delta = float(r[k]) - float(paper[m][k])
                audit.append(dict(method=m, roi=k, count_pct=r[k], paper_table2_pct=paper[m][k],
                                  fig5_label_pct=labels[m][k] if k=='union' else '',
                                  counts_minus_table_pp=f'{delta:.6f}',
                                  same_at_2_decimals=f"{float(r[k]):.2f}" == paper[m][k]))
        write_csv(folder/'coverage_check.csv', audit)
        print('论文表 2 的 PUGPF 合计值为', paper['ols_fusion']['union'] + '%，差异见 coverage_check.csv。')


def check_fusion(data, folder, cfg):
    """只在四个单通道均有效且有权重记录的实测列上复核 P=24 px 的圆周融合。"""
    rows = read_csv(data/'standard_plane_middle_row.csv')
    saved = {int(r['x']): r for r in read_csv(data/'row_weights_p24.csv')
             if r['roi']=='standard_plane' and r['y']=='790' and float(r['period_px'])==24
             and r['valid']=='1' and r['in_roi']=='1'}
    ang = weights.STORED_ANGLES
    fields = [f'single_exposure_{a}°' for a in ang]
    matched = [r for r in rows if r['row']=='790' and r['in_standard_roi']=='1' and
               int(r['x']) in saved and all(r[s+'_phase_rad'] and r[s+'_predicted_sigma_rad']
                                           for s in fields+['ols_fusion'])]
    if not matched:
        raise ValueError('未找到可复核的四通道公共列。')
    cols = [int(r['x']) for r in matched]
    def array(suffix):
        return np.array([[float(r[k+suffix]) for r in matched] for k in fields])
    phases, sd = array('_phase_rad'), array('_predicted_sigma_rad')
    # 绝对相位模 2π 后对应最短周期。CSV 只有最终相位，不能恢复三频中的缺失相移。
    fusion = fuse_phase_channels(np.mod(phases, 2*np.pi), sd**2, np.ones_like(sd, bool),
                                 gate_sigma=cfg['fusion_gate_sigma'],
                                 gate_max_rad=cfg['fusion_gate_max_rad'])
    ref_w = np.array([[float(saved[x][f'w_{a}']) for x in cols] for a in ang])
    ref_phase = np.array([float(r['ols_fusion_phase_rad']) for r in matched])
    ref_sd = np.array([float(r['ols_fusion_predicted_sigma_rad']) for r in matched])
    dphi = np.abs(np.angle(np.exp(1j*(fusion['phase']-ref_phase))))
    dw = np.max(np.abs(fusion['weights']-ref_w), axis=0)
    sigma_new = np.sqrt(fusion['variance'])
    ds = np.abs(sigma_new-ref_sd)
    checks = []
    for i, x in enumerate(cols):
        row = dict(x=x, y=790, phase_wrapped_rad=fusion['phase'][i], sigma_rad=sigma_new[i],
                   phase_abs_circular_diff_rad=dphi[i], sigma_abs_diff_rad=ds[i], max_weight_abs_diff=dw[i])
        for j, a in enumerate(ang):
            row[f'w_{a}'] = fusion['weights'][j, i]
        checks.append(row)
    write_csv(folder/'fusion_check_y790.csv', checks)
    summary = dict(columns=len(cols), max_weight_abs_diff=float(dw.max()),
                   max_phase_circular_diff_rad=float(dphi.max()), max_sigma_diff_rad=float(ds.max()))
    (folder/'fusion_check.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(f'实测剖面复核 {len(cols)} 列，最大权重绝对差 {dw.max():.3g}，最大圆周相位差 {dphi.max():.3g} rad。')
    return summary


def check_roi_versions(data, folder):
    """核对同名采集的两套掩膜计数。只比较各自的有效区域，不合并数据。"""
    original = read_csv(data/'coverage_by_capture.csv')
    alternate = read_csv(data/'archive/mixed_comparison.csv')
    rows = []
    for src, records, field in [('coverage_by_capture.csv',original,'phase_valid_pixels'),
                                ('archive/mixed_comparison.csv',alternate,'phase_pixels')]:
        for method in ('ols_select_partial', 'ols_fusion'):
            subset = [r for r in records if r.get('support','own')=='own'
                      and r['method']==method and r['roi'] in REGIONS[:2]]
            if len(subset)!=2 or {r['roi'] for r in subset}!=set(REGIONS[:2]):
                raise ValueError(f'请检查 {src} 中的材质分区。')
            n = sum(int(r['roi_pixels']) for r in subset)
            v = sum(int(r[field]) for r in subset)
            rows.append(dict(source=src,method=method,union_roi_pixels=n,
                             phase_valid_pixels=v,coverage_pct=f'{100*v/n:.6f}'))
    write_csv(folder/'roi_versions.csv', rows)
    return rows


def analyze_mix(folder, cfg):
    data = ROOT/'data/mix'
    rows, profiles = weights.profiles_from_csv(data/'row_weights_p24.csv',
        SimpleNamespace(metal_row=400, white_row=790, period=24, capture='0001'))
    x, sd = sigma.from_csv(data/'standard_plane_middle_row.csv', 790)
    # 图 7 与图 6(b) 在 x=65..1213 共用相同的显示范围。保留 CSV 原始列。
    plane_cols = profiles['standard_plane'][0]
    keep = (x >= plane_cols[0]) & (x <= plane_cols[-1])
    draw_profiles(folder, rows, profiles, x[keep], sd[:, keep])
    summarize_coverage(read_csv(data/'coverage_by_capture.csv'), folder, compare_paper=True)
    check_roi_versions(data, folder)
    check_fusion(data, folder, cfg['phase_config'])
    print('图 5 原图和表 3 的整片 ROI 均值在 reference 目录。当前输入仅含剖面和统计数据。')


def export_phase_row(results, masks, row, folder):
    d = phase_line_data(results, masks, {'analysis_row':row, 'periods':[24,26,28]})
    export = []
    for x in range(len(d['x'])):
        item = dict(x=x, row=row, in_standard_roi=int(d['roi'][x]))
        for method, values in d['methods'].items():
            for field in ('phase_rad','difference_rad','predicted_sigma_rad'):
                v = values[field][x]
                item[method+'_'+field] = float(v) if np.isfinite(v) else ''
        export.append(item)
    path = folder/'standard_plane_middle_row.csv'
    write_csv(path, export)
    return sigma.from_csv(path, row)


def analyze_maps(results, masks, preview, rows, folder, capture, demo=False):
    """从八种方法的全图结果生成第 3.3 节全部数据。"""
    shape = masks['union'].shape
    if preview is not None and preview.shape != shape:
        raise ValueError('高曝光预览图尺寸与 ROI 不一致。')
    counts = []
    for m in METHODS:
        d = results[m]
        if (d['valid_mask'].shape != shape or d['phase_absolute'].shape != shape
                or d['variance'].shape != (3, *shape)):
            raise ValueError(f'{m} 相位、方差和 ROI 尺寸不一致。')
        valid = d['valid_mask'].astype(bool) & np.isfinite(d['phase_absolute'])
        for k in REGIONS:
            counts.append(dict(method=m, capture_name=capture, roi=k, roi_pixels=int(masks[k].sum()),
                               phase_valid_pixels=int((valid & masks[k]).sum())))
    write_csv(folder/'coverage_by_capture.csv', counts)
    summarize_coverage(counts, folder)
    pugpf = results['ols_fusion']
    if pugpf['fusion_weights'].shape != (3, 4, *shape):
        raise ValueError('fusion_weights 应为 (3,4,H,W)。')
    w = pugpf['fusion_weights'][0]  # 三频采集顺序固定，P = 24 px
    valid = pugpf['valid_mask'].astype(bool) & np.isfinite(pugpf['phase_absolute']) & masks['union']
    weights.validate_weights(w, valid, 24)
    table3, records, profiles = [], [], {}
    for key in weights.MATERIALS:
        summary, _ = weights.summarize(capture, 24, key, masks[key], valid, w,
                                       pugpf.get('fusion_branch_fallback'))
        table3.append(dict(roi=key, **{f'w_{a}':summary[f'mean_w{a}_pct'] for a in weights.ANGLES}))
        y = rows[key]
        x, ok, values = weights.profile_data(masks[key], valid, w, y)
        profiles[key] = x, ok, values
        for i, col in enumerate(x):
            records.append(dict(capture=capture, period_px=24, roi=key, y=y, x=int(col),
                                in_roi=int(masks[key][y,col]), valid=int(ok[i]),
                                **{f'w_{a}':values[j,i] if ok[i] else ''
                                   for j,a in enumerate(weights.ANGLES)}))
    write_csv(folder/'Table3_from_maps_pct.csv', table3)
    write_csv(folder/'row_weights_p24.csv', records)
    y = rows['standard_plane']
    x, sd = export_phase_row(results, masks, y, folder)
    draw_phase_maps(folder, results, masks, preview, y, demo)
    draw_profiles(folder, rows, profiles, x, sd, demo)
