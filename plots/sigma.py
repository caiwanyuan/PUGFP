"""图 7。八种方法使用各自的有效列，缺测列留空。"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 保留实验程序的内部方法 ID。图例名称、颜色和线宽可在这里修改。
# ID                            图例                       颜色        线宽(pt)
METHODS = (
    ("single_exposure_0°",   "0° High Exposure",        "#2171b5", 0.56),
    ("single_exposure_45°",  "45° High Exposure",       "#13a6b2", 0.56),
    ("single_exposure_90°",  "90° High Exposure",       "#974832", 0.62),
    ("single_exposure_135°", "135° High Exposure",      "#cc629d", 0.56),
    ("multiple_exposure",    "0° Dual Exposure",        "#e67e1f", 0.57),
    ("polarization_fusion",  "Max-Modulation Selection", "#25864e", 0.59),
    ("ols_select_partial",   "Min-Variance Selection",  "#a08000", 0.72),
    ("ols_fusion",           "PUGPF(Proposed)",         "#70359f", 0.95),
)
FIGURE_MM = (180, 91)
CSV_NAME = "standard_plane_middle_row.csv"
SIGMA_FIELDS = [method + "_predicted_sigma_rad" for method, *_ in METHODS]


def from_csv(path, row):
    """只读 *_predicted_sigma_rad 字段。它们已是标准差，单位 rad。"""
    samples = {}
    rows = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = ["x", "row", "in_standard_roi", *SIGMA_FIELDS]
        missing = [field for field in required if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name} 缺少字段 {', '.join(missing)}。"
                             f"请使用 {CSV_NAME}。")
        for record in reader:
            y = int(record["row"])
            rows.add(y)
            if y != row or int(record["in_standard_roi"]) != 1:
                continue
            x = int(record["x"])
            if x in samples:
                raise ValueError(f"{path.name} 有重复列坐标 (x={x}, y={row})。")
            samples[x] = [float(record[k].strip() or "nan") for k in SIGMA_FIELDS]
    if row not in rows:
        raise LookupError(f"{path.name} 包含的行号为 {sorted(rows)}，未包含 y={row}。")
    if not samples:
        raise ValueError(f"第 {row} 行未穿过标准平面 ROI。")
    # 按真实横坐标恢复整数网格。即使 CSV 缺了一整行记录，也会断开相邻曲线。
    x = np.arange(min(samples), max(samples) + 1)
    values = np.full((len(METHODS), x.size), np.nan)
    for col, sds in samples.items():
        values[:, col - x[0]] = sds
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f"{path.name} 含无穷大或负的相位标准差，请核对数据。")
    return x, values


def draw(x, sd, unit):
    """不平滑、不降采样。原始数据单位为 rad，只在显示时换算。"""
    scale = 1000.0 if unit == "mrad" else 1.0
    fig, ax = plt.subplots(figsize=tuple(mm / 25.4 for mm in FIGURE_MM))
    fig.subplots_adjust(left=.108, right=.977, top=.966, bottom=.324)
    lines = []
    for (_, label, color, width), profile in zip(METHODS, sd):
        line, = ax.plot(x, profile * scale, lw=width, color=color, label=label,
                        solid_capstyle="round", solid_joinstyle="round")
        lines.append(line)
    ax.set_xlim(x[0], x[-1])
    ax.margins(y=.055)
    ax.set_xlabel("Column index, $x$", labelpad=3)
    ax.set_ylabel(f"Predicted phase SD ({unit})", labelpad=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, min_n_ticks=4))
    ax.tick_params(direction="out", length=3, width=.65, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce1e5", linewidth=.5)
    for edge in ("right", "top"):
        ax.spines[edge].set_visible(False)

    # Matplotlib 按列填充图例：首行显示四个单通道，次行显示四种对照/融合方法。
    handles = [lines[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .018),
                        ncol=4, frameon=False, fontsize=9.1, columnspacing=1.15,
                        handlelength=1.65, handletextpad=.42, labelspacing=.5, borderpad=.2)
    for line in legend.get_lines():
        line.set_linewidth(1.8)
    legend.get_texts()[-1].set_weight("bold")
    return fig
