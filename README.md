# PUGPF · 第 3.3 节混合 HDR 实验

同一视场内的高反射标准平面与黑色金属。这里的 `mix` 对应原工程 `mixed`，范围为图 5–7、表 2–3。只计算相位、覆盖率和权重，无需三维标定。

## 1. 使用包内实测数据

解压后进入含 `run.py` 的目录，建议使用 Python 3.12。在终端运行以下两条命令。

```bash
python -m pip install -r requirements.txt
python run.py
```

默认运行 `mix`。结果位于 `results/mix/`，再次运行会更新该目录中的同名文件。

| 输出 | 用途 |
| --- | --- |
| `Fig6_*.png/pdf` | 周期 24 px 的通道权重，黑色金属第 400 行，平面第 790 行 |
| `Fig7_*.png/pdf` | 平面第 790 行的八种方法预测相位标准差，单位 rad |
| `fusion_check_y790.csv` | 对四通道均有效的 1,000 列重新融合，逐列对照存档 |
| `Table2_from_counts_pct.csv`、`coverage_check.csv` | 重算八种方法的覆盖率，核对论文表 2 与图 5 标注 |

**数据范围**　随包提供 `mix` 实测 CSV、投稿稿图 5–7 和表 2–3。当前材料中没有该场景完整的 72 张 BMP、原始 ROI 或逐像素结果。图 5 原图和表 3 的整区均值可在 `reference/` 查看，重新计算需用下节的完整输入。两套 ROI 的覆盖率分别为 99.09% 和 99.05%，详见 [数据说明](data/mix/NOTES.md)。

## 2. 用完整数据重算图 5–7 和表 2–3

**已有原工程结果**　将路径换成包含各方法子目录和 `_captures` 的那一级。

```bash
python run.py saved --run "D:/results/0001/mixed_实际批次名" --capture 0001
```

**从原始条纹计算**　将 72 张 8 位灰度 DoFP 马赛克 BMP 放在 `data/mix/0001/`。按文件名末尾数字排序，前 36 张低曝光，后 36 张高曝光。每组依次为 24、26、28 px 三个周期，每周期 12 步。只有 0° 双曝光对照使用低曝光图。

将掩膜放到 `data/mix/mixed.npz`。如无掩膜，在有图形界面的电脑运行 `python select_roi.py`，依次圈选平面和金属。单击起点闭合，Enter 确认，R 重画。重新圈选会改变统计分母。

```bash
python run.py raw
```

也可以保留原有文件位置，使用下列命令。剖面行号从 0 起算，若 ROI 改变，按实际位置调整两行。

```bash
python run.py raw --frames "D:/PUGPF_data/mix/0001" --roi "D:/rois/mixed.npz" --metal-row 400 --plane-row 790
```

完整结果保存到 `results/raw_时间戳/` 或 `results/saved_时间戳/`。默认用 CPU。已配置 CUDA 12 的环境可安装 `requirements-gpu.txt`，在 raw 命令末尾加 `--backend cuda`。

## 3. 核心代码与自测

- `core/four_method_core.py` 串联八种方法。参数见 `experiment_mixed.json`。
- `core/ols_phase.py` 以至少 6 个有效相移观测拟合正余弦系数及协方差。
- `core/phase_pipeline.py` 将各通道对齐到共同网格并传播相位方差。
- `core/channel_fusion.py` 以最小方差通道为参考，检查相位一致性，再按逆方差做圆周加权。
- `core/polar_hdr_compare.py` 完成三频展开与风险估计。`analysis_mix.py` 统计表格并调用绘图代码。

运行 `python run.py demo` 可用自动生成的 72 帧微型合成条纹测试完整流程。测试数据与实测数据分开保存。运行 `python -m unittest discover -s tests -v` 可执行单元测试。
