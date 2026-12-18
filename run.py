"""PUGPF | 第 3.3 节，高反射平面和黑色金属的混合 HDR 实验。"""
import argparse
from datetime import datetime
import json
from pathlib import Path

from analysis_mix import ROOT, analyze_mix, analyze_maps
from mix_io import load_saved, row_numbers, solve_raw, make_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='mix', choices=['mix','raw','saved','demo'],
                        help='mix 实测 CSV，raw 从 BMP 计算，saved 读取旧结果，demo 合成自测')
    parser.add_argument('--frames', type=Path, help='72 帧原始 BMP 所在文件夹')
    parser.add_argument('--roi', type=Path, help='包含 standard_plane 和 metal 的 NPZ')
    parser.add_argument('--run', type=Path, help='原工程 mixed 批次目录，或本程序的 maps 文件夹')
    parser.add_argument('--capture', default='0001')
    parser.add_argument('--backend', choices=['cpu','auto','cuda'], default='cpu')
    parser.add_argument('--metal-row', type=int, help='黑色金属行号，默认 400')
    parser.add_argument('--plane-row', type=int, help='高反射平面行号，默认 790')
    parser.add_argument('--out', type=Path, help='指定一个空的输出目录')
    args = parser.parse_args()
    cfg = json.loads((ROOT/'experiment_mixed.json').read_text(encoding='utf-8-sig'))
    if not args.capture or args.capture in ('.','..') or any(ch in args.capture for ch in '/\\:'):
        parser.error('采集编号应为单个文件夹名。')
    if (args.mode=='saved') != bool(args.run):
        parser.error('saved 模式需要 --run，其他模式不接受 --run。')
    if args.frames and args.mode!='raw':
        parser.error('--frames 仅用于 raw 模式。')
    if args.mode in ('mix','demo') and any(v is not None for v in (args.roi,args.metal_row,args.plane_row)):
        parser.error('mix 和 demo 使用各自的固定剖面，其他区域请用 raw 或 saved 模式。')
    if args.mode in ('mix','saved') and args.backend!='cpu':
        parser.error('仅 raw 和 demo 模式涉及 CUDA 求解。')
    if args.mode in ('mix','demo') and args.capture!='0001':
        parser.error('mix 和 demo 模式使用固定采集号。')
    demo = args.mode=='demo'
    out = args.out
    if out is None:
        folder = 'mix' if args.mode=='mix' else args.mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out = ROOT/'results'/folder
    out = out.expanduser().resolve()
    if args.out and out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('--out 应指向新目录或空目录。')
    if args.frames and (out==args.frames.resolve() or args.frames.resolve() in out.parents):
        parser.error('输出目录不能位于原始数据目录内。')
    out.mkdir(exist_ok=True, parents=True)
    if args.mode=='mix':
        analyze_mix(out, cfg)
    else:
        metal = cfg['metal_row'] if args.metal_row is None else args.metal_row
        plane = cfg['plane_row'] if args.plane_row is None else args.plane_row
        if args.mode=='saved':
            res, masks, preview, demo = load_saved(args.run.resolve(), args.capture, args.roi)
            if demo:
                metal = None if args.metal_row is None else metal
                plane = None if args.plane_row is None else plane
            rows = row_numbers(masks, metal, plane)
        else:
            if demo:
                frames, roi = make_demo(out)
                metal, plane = None, None
            else:
                frames = (args.frames or ROOT/cfg['input_root']).expanduser().resolve()
                roi = (args.roi or ROOT/cfg['roi_file']).expanduser().resolve()
            res, masks, preview, rows = solve_raw(frames, roi, cfg, out, args.backend, args.capture,
                                                  metal, plane, demo)
        if demo:
            print('注意：合成条纹仅作程序自测。')
            (out/'SYNTHETIC_TEST_ONLY.txt').write_text('Software test only. Synthetic data.\n', encoding='utf-8')
        analyze_maps(res, masks, preview, rows, out, args.capture, demo)
    print('结果已保存到', out)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        raise SystemExit(f'处理失败：{exc}') from exc
