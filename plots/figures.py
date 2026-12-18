"""重绘第 3.3 节图 5–7。两个剖面图直接使用原有绘图函数。"""
import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt

from core.profiles import finite_limits
from . import weights, sigma


def save(fig, folder, stem, demo=False, dpi=600):
    try:
        if demo:
            fig.text(.99, .984, 'SYNTHETIC TEST', ha='right', va='top',
                     color='#a12636', size=7, weight='bold')
        for ext in ('png', 'pdf'):
            fig.savefig(folder / f'{stem}.{ext}', dpi=dpi, facecolor='white')
    finally:
        plt.close(fig)


def draw_profiles(folder, row_numbers, profiles, x, sd, demo=False):
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ('Arial', 'Liberation Sans') if n in installed), 'DejaVu Sans')
    with matplotlib.rc_context({'font.family':family, 'pdf.fonttype':42, 'savefig.bbox':None}):
        with matplotlib.rc_context({'mathtext.fontset':'custom', 'mathtext.it':f'{family}:italic',
                                    'mathtext.rm':family, 'mathtext.bf':f'{family}:bold',
                                    'mathtext.cal':family}):
            fig = weights.draw_heatmap(row_numbers, profiles)
            save(fig, folder, 'Fig6_weight_heatmap_p24', demo)
        with matplotlib.rc_context({'font.size':9.4, 'axes.labelsize':10.2, 'axes.linewidth':.7,
                                    'axes.edgecolor':'#34404a', 'text.color':'#17232c',
                                    'mathtext.fontset':'dejavusans', 'path.simplify':False}):
            fig = sigma.draw(x, sd, 'rad')
            save(fig, folder, f"Fig7_predicted_phase_sd_y{row_numbers['standard_plane']}", demo)


def draw_phase_maps(folder, results, masks, preview, y, demo=False):
    """按原工程 experiment_plots._phase_figures 的共享相位色标与固定分母绘制。"""
    mask = masks['union']
    maps = {m:np.where(mask & r['valid_mask'], r['phase_absolute'], np.nan)
            for m, r in results.items()}
    lo, hi = finite_limits(maps.values())
    cmap = plt.get_cmap('turbo').copy()
    cmap.set_bad('black')
    fig, axs = plt.subplots(3, 3, figsize=(13, 10.6), layout='constrained')
    axs = axs.ravel()
    if preview is not None:
        axs[0].imshow(preview, cmap='gray', vmin=0, vmax=255)
        axs[0].set_title('High-exposure mean intensity')
    else:
        axs[0].imshow(mask, cmap='gray', vmin=0, vmax=1)
        axs[0].set_title('Evaluation mask (intensity unavailable)')
    xx = np.where(masks['standard_plane'][y], np.arange(mask.shape[1]), np.nan)
    for ax, (key, label, *_) in zip(axs[1:], sigma.METHODS):
        a = maps[key]
        pct = np.count_nonzero(np.isfinite(a)) * 100 / mask.sum()
        im = ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
        ax.set_title(f'{label}\nPhase coverage: {pct:.2f}%')
        ax.plot(xx, np.full(xx.shape, y), color='#e845dd', lw=.65)
    for ax in axs:
        ax.set(xlabel='Cell-center x', ylabel='Cell-center y')
        ax.tick_params(labelsize=8)
    fig.colorbar(im, ax=list(axs), label='Absolute phase (rad)', shrink=.8, fraction=.03)
    if demo:
        fig.suptitle('Synthetic HDR scene  |  software test only', color='#a12636', size=14)
    save(fig, folder, 'Fig5_absolute_phase_comparison', dpi=240)
