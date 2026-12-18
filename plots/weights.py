"""图 6 与表 3。原始权重顺序为 0、135、45、90 度。"""
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

STORED_ANGLES = (0, 135, 45, 90)
ANGLES = (0, 45, 90, 135)
MATERIALS = {"metal": "Black metal", "standard_plane": "Reference plane"}
LABELS_CN = {"metal": "黑色金属", "standard_plane": "白色标准块"}
INVALID = "#d1d6da"
INK = "#152731"
FIGURE_MM = (180, 62)
TITLE_SIZE = 10.5
LABEL_SIZE = 9.8
TICK_SIZE = 9.4


def validate_weights(weights, valid, period):
    """Keep the saved values, including exact one-hot decisions and true zeros."""
    for channel in weights:
        values = channel[valid]
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"周期 {period:g} px 的有效区域中存在非有限或超出 [0,1] 的权重。")
    sums = weights.sum(axis=0, dtype=np.float64)[valid]
    bad = np.count_nonzero(np.abs(sums - 1) > 1e-5)
    if bad:
        raise ValueError(f"周期 {period:g} px 中有 {bad} 个有效像素的权重和偏离 1，"
                         "请核对输入的权重数据。")


def choose_row(mask, requested, material):
    rows = np.flatnonzero(mask.any(axis=1))
    if requested is None:
        return int(rows[len(rows)//2])
    if requested not in rows:
        raise ValueError(f"{LABELS_CN[material]}的 y={requested} 未经过 ROI。"
                         f"行界限为 {rows[0]}–{rows[-1]}，从 0 编号。")
    return requested


def profile_data(roi, valid, weights, y):
    cols = np.flatnonzero(roi[y])
    x = np.arange(cols[0], cols[-1]+1)
    ok = valid[y, x] & roi[y, x]
    values = np.stack([weights[STORED_ANGLES.index(angle), y, x] for angle in ANGLES])
    # Keep the original x coordinates. Holes will be gray, not interpolated.
    return x, ok, values


def profiles_from_csv(path, args):
    """Read the long-format row_weights CSV exported by plot_mixed_channel_weights.py."""
    selected = {"metal": args.metal_row, "standard_plane": args.white_row}
    samples = {key: {} for key in MATERIALS}
    rows = {}
    captures = set()
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        fields = {"capture", "period_px", "roi", "x", "y", "valid", "in_roi"}
        weight_fields = [f"w_{angle}" for angle in ANGLES]
        missing = fields.union(weight_fields).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"需要原始 row_weights CSV，缺少列 {sorted(missing)}。")
        for row in reader:
            key = row["roi"]
            if key not in MATERIALS or float(row["period_px"]) != args.period:
                continue
            if args.capture and row["capture"] != args.capture:
                continue
            y = int(row["y"])
            if selected[key] is not None and y != selected[key]:
                continue
            captures.add(row["capture"])
            if len(captures) > 1:
                raise ValueError("CSV 中有多个采集，请用 --capture 选择一个。")
            if rows.setdefault(key, y) != y:
                raise ValueError("CSV 中有多条剖面，请用 --metal-row 和 --white-row 指定行号。")
            x = int(row["x"])
            if x in samples[key] or x < 0:
                raise ValueError(f"{path} 第 {reader.line_num} 行的列坐标重复或越界。")
            ok = bool(int(row["valid"]) and int(row["in_roi"]))
            samples[key][x] = [float(row[k]) for k in weight_fields] if ok else None

    profiles = {}
    for key, points in samples.items():
        if not points:
            raise ValueError(f"没有与采集、周期和行号匹配的{LABELS_CN[key]}剖面。")
        x = np.arange(min(points), max(points) + 1)
        values = np.zeros((len(ANGLES), x.size))
        ok = np.zeros(x.size, dtype=bool)
        for col, weights in points.items():
            if weights is not None:
                ok[col - x[0]] = True
                values[:, col - x[0]] = weights
        validate_weights(values, ok, args.period)
        profiles[key] = x, ok, values
    return rows, profiles


def exclusive_90_range(x, ok, values):
    """Find the longest run of valid columns contributed solely by the 90° channel."""
    sole = ok & (values[ANGLES.index(90)] == 1.0) & (np.count_nonzero(values, axis=0) == 1)
    # Both input readers use consecutive columns and explicitly mask missing columns.
    edges = np.flatnonzero(np.diff(sole.astype(np.int8), prepend=0, append=0))
    if not edges.size:
        return None
    starts, stops = edges[::2], edges[1::2]
    longest = int(np.argmax(stops - starts))
    first, last = starts[longest], stops[longest] - 1
    if last == first:
        return None
    return int(x[first]), int(x[last])


def mark_interval(ax, first, last):
    """Trace pixel edges, including both endpoint columns, across all four channels."""
    box = Rectangle(
        (first - .5, -.025), last - first + 1, 1.05,
        transform=ax.get_xaxis_transform(), clip_on=False, zorder=5,
        fill=False, edgecolor="#14191e", linewidth=.85, linestyle=(0, (3, 2)),
    )
    # A thin white outline keeps the dashed frame visible on both ends of the scale.
    box.set_path_effects([path_effects.withStroke(linewidth=1.8, foreground="white")])
    ax.add_artist(box)


def draw_heatmap(rows, profiles):
    """Draw both materials with a shared 0–100% linear color scale."""
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(INVALID)
    fig = plt.figure(figsize=tuple(mm / 25.4 for mm in FIGURE_MM), facecolor="white")
    spans = [profiles[key][0].size for key in MATERIALS]
    # Use the same column pitch when both panels have room for their titles.
    widths = [max(span, max(spans) * 0.37) for span in spans]
    grid = fig.add_gridspec(1, 2, left=.069, right=.975, top=.84, bottom=.395,
                           wspace=.205, width_ratios=widths)
    for i, (key, title) in enumerate(MATERIALS.items()):
        x, ok, values = profiles[key]
        data = np.ma.array(100.0 * values, mask=np.broadcast_to(~ok, values.shape))
        ax = fig.add_subplot(grid[0, i])
        image = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto",
                          origin="upper", interpolation="nearest",
                          extent=(x[0] - .5, x[-1] + .5, 3.5, -.5))
        ax.set_yticks(range(len(ANGLES)))
        ax.set_yticklabels([f"{a}°" for a in ANGLES])
        ax.tick_params(axis="y", length=0, pad=4, labelsize=TICK_SIZE, colors=INK)
        ax.tick_params(axis="x", length=2.5, width=.6, pad=3, labelsize=TICK_SIZE, colors=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=round(13 * widths[i] / sum(widths)),
                                              integer=True, steps=[1, 2, 2.5, 5, 10]))
        for edge in (.5, 1.5, 2.5):
            ax.axhline(edge, color="white", linewidth=.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"({chr(97+i)}) {title}", loc="left",
                     color=INK, fontsize=TITLE_SIZE, fontweight="bold", pad=7)
        ax.set_xlabel("Column index, $x$", labelpad=2.5, fontsize=LABEL_SIZE, color=INK)
        if key == "standard_plane":
            interval = exclusive_90_range(x, ok, values)
            if interval is not None:
                first, last = interval
                mark_interval(ax, first, last)
                print(f"  标准平面 y={rows[key]}，仅 90° 通道贡献的最长连续区间为 "
                      f"x={first}–{last}，共 {last - first + 1} 列。")

    has_invalid = any(not ok.all() for _, ok, _ in profiles.values())
    left = .30 if has_invalid else .39
    cax = fig.add_axes([left, .114, .425, .052])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=2, labelsize=TICK_SIZE, colors=INK)
    fig.text(left - .02, .14, "Normalized weight (%)", ha="right", va="center",
             color=INK, fontsize=LABEL_SIZE)
    if has_invalid:
        fig.add_artist(Rectangle((.775, .114), .018, .052, transform=fig.transFigure,
                                 facecolor=INVALID, edgecolor="none"))
        fig.text(.803, .14, "Invalid / gap", ha="left", va="center",
                 fontsize=LABEL_SIZE, color=INK)
    return fig


def summarize(name, period, material, roi, valid, weights, fallback):
    support = valid & roi
    n = int(support.sum())
    count = int(roi.sum())
    # Work on the full-resolution final support; plot sampling never enters a statistic.
    w = weights[:, support].astype(np.float64, copy=False)
    contributors = np.count_nonzero(w > 0, axis=0)
    multi = contributors >= 2
    shared = dict(capture=name, period_px=period, roi=material, roi_pixels=count,
                  valid_pixels=n, phase_coverage_pct=100*n/count)
    summary = dict(shared)
    details = []
    for angle in ANGLES:
        values = w[STORED_ANGLES.index(angle)]
        active = values > 0
        mean = float(values.mean()) * 100 if n else None
        summary[f"mean_w{angle}_pct"] = mean
        details.append(dict(
            **shared, angle_deg=angle, mean_weight_pct=mean,
            positive_weight_pct=100*float(active.mean()) if n else None,
            mean_when_positive_pct=100*float(values[active].mean()) if active.any() else None,
            sole_contributor_pct=100*float((active & ~multi).mean()) if n else None,
            mean_on_multichannel_pixels_pct=100*float(values[multi].mean()) if multi.any() else None,
        ))
    for k in range(1, 5):
        summary[f"n{k}_pct"] = 100*float((contributors == k).mean()) if n else None
    summary["multi_channel_pct"] = 100*float(multi.mean()) if n else None
    summary["mean_effective_channels"] = float(np.mean(1 / (w*w).sum(axis=0))) if n else None
    summary["branch_fallback_pct"] = (100*float(fallback[support].mean())
                                      if n and fallback is not None else None)
    return summary, details
