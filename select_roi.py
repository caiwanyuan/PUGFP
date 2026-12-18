"""为原始 72 帧采集圈选高反射平面、黑色金属两个多边形。"""
import argparse
from pathlib import Path
import hashlib
import json
import tempfile
import numpy as np
from PIL import Image
from core.dataset_io import load_config, discover_frames
from core.polarization_layout import PARITIES
from core.run_comparison import write_json


def make_preview(cfg: dict) -> np.ndarray:
    """Max of four parity means from first 12 steps at highest available exposure."""
    files = discover_frames(cfg)
    offset = 36 if cfg["exposure_mode"] == "dual" else 0
    mean = np.zeros(cfg["raw_shape"], dtype=np.float64)
    for path in files[offset:offset + 12]:
        with Image.open(path) as image:
            mean += np.asarray(image, dtype=np.float64) / 12.0
    background = np.max(np.stack([mean[r::2, c::2] for r, c in PARITIES]), axis=0)
    # Percentile stretch is exclusively a GUI/display operation.
    low, high = np.percentile(background, [1, 99])
    if high <= low:
        low, high = float(background.min()), float(background.max())
    # Brighten weak dark-object detail only in the ROI selection display.
    return np.sqrt(np.clip((background - low) / max(high - low, 1.0), 0, 1))


def polygon_mask(vertices, shape):
    from matplotlib.path import Path as PolygonPath
    if len(vertices) < 3:
        raise ValueError("A polygon requires at least three vertices")
    yy, xx = np.indices(shape)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    return PolygonPath(np.asarray(vertices)).contains_points(points, radius=1e-9).reshape(shape)


def choose_masks(preview,names,shape='polygon',exclude_count=0):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import PolygonSelector,RectangleSelector
    plt.rcParams['font.family']='DejaVu Sans'
    labels=list(names)+['exclude_%d'%(i+1) for i in range(exclude_count)]
    fig,ax=plt.subplots(figsize=(12,8)); ax.imshow(preview,cmap='gray',vmin=0,vmax=1)
    ax.set(xlabel='Cell-center x',ylabel='Cell-center y')
    state={'index':0,'vertices':None,'selector':None,'cancelled':False}
    masks={}; selections={}
    def title(note=''):
        name=labels[state['index']].replace('_',' ').upper()
        ax.set_title('Select '+name+' | ENTER accept | R redraw | ESC cancel\n'+note,fontsize=11)
        fig.canvas.draw_idle()
    def selected_polygon(vertices): state['vertices']=list(vertices);title('Closed polygon ready. Press ENTER.')
    def selected_rectangle(a,b):
        if None in (a.xdata,a.ydata,b.xdata,b.ydata): return
        x0,x1=sorted((a.xdata,b.xdata)); y0,y1=sorted((a.ydata,b.ydata))
        selected_polygon([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
    def new_selector():
        if state['selector'] is not None:
            state['selector'].disconnect_events();state['selector'].set_visible(False)
        state['vertices']=None
        if shape=='rectangle':
            state['selector']=RectangleSelector(ax,selected_rectangle,useblit=True,button=[1],interactive=True,
                props={'facecolor':'none','edgecolor':'cyan','linewidth':2})
        else:
            state['selector']=PolygonSelector(ax,selected_polygon,props={'color':'cyan','linewidth':2})
        title('Keep flat-plane ROIs inside their edges. Exclusions remove holes from every ROI.')
    def key(event):
        if event.key=='escape': state['cancelled']=True;plt.close(fig);return
        if event.key in ('r','R'): new_selector();return
        if event.key not in ('enter','return'): return
        verts=state['vertices']
        if shape=='rectangle' and verts is not None:
            x0,x1,y0,y1=state['selector'].extents
            verts=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        if verts is None or len(verts)<3: title('Draw and close a region first.');return
        mask=polygon_mask(verts,preview.shape)
        if not mask.any(): title('Empty ROI. Press R.');return
        name=labels[state['index']]
        if name in names and any((mask&masks[n]).any() for n in names if n in masks):
            title('Object ROIs must not overlap. Press R.');return
        masks[name]=mask;selections[name]=[list(map(float,v)) for v in verts]
        p=np.vstack((verts,verts[0]));ax.plot(p[:,0],p[:,1],color='yellow' if name in names else 'red')
        state['selector'].disconnect_events();state['selector'].set_visible(False)
        if state['index']==len(labels)-1: plt.close(fig)
        else: state['index']+=1;new_selector()
    fig.canvas.mpl_connect('key_press_event',key);new_selector();plt.show()
    if state['cancelled'] or len(masks)!=len(labels): raise RuntimeError('ROI selection cancelled; no masks saved')
    exclude=np.zeros(preview.shape,bool)
    for n,m in masks.items():
        if n not in names: exclude|=m
    return {n:masks[n]&~exclude for n in names},selections


def main():
    base = Path(__file__).resolve().parent
    config = json.loads((base/'experiment_mixed.json').read_text(encoding='utf-8-sig'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, default=base/config['input_root'])
    parser.add_argument('--out', type=Path, default=base/config['roi_file'])
    args = parser.parse_args()
    path = args.out.resolve()
    meta = path.with_name(path.stem+'_metadata.json')
    if path.suffix.lower()!='.npz' or path.exists() or meta.exists():
        parser.error('请为 --out 指定新的 .npz 文件，已有 ROI 与元数据不会覆盖。')
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        opts = dict(config['phase_config'], dataset_dir=str(args.frames.resolve()),
                    output_dir=str(temp/'out'), roi_file=str(path))
        write_json(temp/'config.json', opts)
        cfg = load_config(temp/'config.json')
        preview = make_preview(cfg)
    names = ('standard_plane', 'metal')
    masks, polygons = choose_masks(preview, names)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **masks, union=masks['standard_plane'] | masks['metal'])
    write_json(meta, dict(experiment_type='mixed', reference_sample=args.frames.resolve().name,
                          input_fingerprint=cfg['input_fingerprint'], polygons=polygons,
                          mask_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print('ROI 已保存', path)
    for k in names:
        rows = np.flatnonzero(masks[k].any(axis=1))
        print(k, '有效行范围', rows[0], '至', rows[-1])


if __name__=='__main__':
    main()
