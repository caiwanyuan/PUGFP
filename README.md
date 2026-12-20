## Method Overview

<p align="center">
  <img src="./Fig1_polarization_fpp_method.png"
       width="100%"
       alt="Overview of the proposed PUGPF framework">
</p>

<p align="center">
  <b>Figure 1.</b> Overview of the proposed phase-uncertainty-guided
  polarization fusion (PUGPF) framework.
  (a) Polarized fringe projection.
  (b) Polarization fringe acquisition.
  (c) Uncertainty-guided phase fusion.
  (d) Phase-to-shape reconstruction.
</p>

This repository contains the code and measured CSV data for Section 3.3 of *Phase-uncertainty-guided fusion of polarization channels for high dynamic range fringe projection profilometry* (Figures 5–7 and Tables 2–3).

The experiment compares eight methods on a highly reflective reference plane and a black metal sample in the same field of view. It evaluates phase, valid phase coverage, and polarization channel weights. No 3D calibration is required. The `mix` dataset corresponds to `mixed` in the original project.

## 1. Run the experiment with the included CSV files

We recommend Python 3.12. Run these commands from the repository root, where `run.py` is located.

```bash
python -m pip install -r requirements.txt
python run.py
```

The default mode, `mix`, writes to `results/mix/`. Running it again overwrites files with the same names.

| Output | Description |
| --- | --- |
| `Fig6_weight_heatmap_p24.png` and `.pdf` | Channel weights for the 24 px fringe period along row 400 of the metal sample and row 790 of the plane. |
| `Fig7_predicted_phase_sd_y790.png` and `.pdf` | Predicted phase standard deviation in radians for all eight methods along row 790 of the plane. |
| `fusion_check_y790.csv` and `fusion_check.json` | Comparison of recomputed and archived fusion results at 1,000 columns where all four channels are valid. The JSON file summarizes the largest differences. |
| `Table2_from_counts_pct.csv` and `coverage_check.csv` | Coverage percentages recomputed from pixel counts for all eight methods, with comparisons to Table 2 and the labels in Figure 5. |
| `roi_versions.csv` | Combined coverage across the plane and metal regions of interest (ROIs) for each set of masks. |

### What the included data can reproduce

The [measured CSV files](data/mix/) let you regenerate Figures 6 and 7, check the fusion calculation, and recompute coverage from archived pixel counts. The [reference files](reference/) include Figures 5–7 and Tables 2–3 from the manuscript.

Regenerating the absolute phase maps in Figure 5 and the mean channel weights over each full ROI in Table 3 requires the inputs described in Section 2. This release omits the original 72 BMP frames, ROI masks, and per-pixel results.

**Coverage depends on the ROI masks.** PUGPF covers **99.09%** of the combined ROI in the eight-method dataset and **99.05%** in the archived dataset. Table 2 reports 99.05%. The combined percentage alone cannot identify which masks were used for the manuscript. See the [data notes](data/mix/NOTES.md) (in Chinese) for pixel counts by material.

## 2. Regenerate Figures 5–7 and Tables 2–3 with complete data

Use either saved per-pixel results or the original fringe images and ROI masks.

### Option A. Load saved results

Set `--run` to the directory containing `_captures/` and the individual method directories. This can be a `mixed` run from the original project or the `maps/` directory from a previous `raw` run.

```bash
python run.py saved --run "D:/results/0001/mixed_example" --capture 0001
```

### Option B. Process raw fringe images

Place all **72 frames** in `data/mix/0001/` as 8-bit grayscale BMP files. Keep the original mosaic from the division-of-focal-plane (DoFP) polarization camera. The loader sorts the files by the number at the end of each filename, before `.bmp`.

| Frames in sorted order | Exposure | Fringe periods in acquisition order | Phase steps per period |
| --- | --- | --- | --- |
| 1–36 | Low | 24, 26, 28 px | 12 |
| 37–72 | High | 24, 26, 28 px | 12 |

Only the 0° dual-exposure baseline uses the low-exposure frames.

Save two nonoverlapping binary masks named `standard_plane` and `metal` in `data/mix/mixed.npz`. For the original 2448 × 2048 images, each mask has shape `(1024, 1224)` (rows, columns).

To create the masks on a computer with a graphical display, run the following command.

```bash
python select_roi.py
```

Outline the plane first, then the metal sample. Click the starting point to close each polygon. Press **Enter** to accept it or **R** to redraw it. Coverage is the fraction of pixels in the ROI with a valid absolute phase. Redrawing the ROI can change that fraction.

Once the frames and masks are in place, run the solver.

```bash
python run.py raw
```

To use files in other locations, specify both paths. Row indices start at zero on the mask grid. Adjust each row so that it crosses the corresponding ROI.

```bash
python run.py raw --frames "D:/PUGPF_data/mix/0001" --roi "D:/rois/mixed.npz" --metal-row 400 --plane-row 790
```

### Output directories and GPU support

The program saves each run in `results/raw_<timestamp>/` or `results/saved_<timestamp>/`. The default backend is the CPU. On a system configured for CUDA 12, install the optional GPU dependencies and select the CUDA backend for raw processing.

```bash
python -m pip install -r requirements-gpu.txt
python run.py raw --backend cuda
```

## 3. Code overview and tests

| Module | Role |
| --- | --- |
| [`core/four_method_core.py`](core/four_method_core.py) | Runs all eight methods with the settings in [`experiment_mixed.json`](experiment_mixed.json). |
| [`core/ols_phase.py`](core/ols_phase.py) | Estimates the sine and cosine coefficients and their covariance from at least six valid phase-shifting observations. |
| [`core/phase_pipeline.py`](core/phase_pipeline.py) | Aligns the polarization channels on a common grid and propagates phase variance. |
| [`core/channel_fusion.py`](core/channel_fusion.py) | Checks phase consistency against the minimum-variance channel, then combines the accepted phases using an inverse-variance-weighted circular mean. |
| [`core/polar_hdr_compare.py`](core/polar_hdr_compare.py) | Unwraps phase across the three fringe frequencies and estimates the risk of unwrapping errors. |
| [`analysis_mix.py`](analysis_mix.py) | Computes the table entries and generates the figures. |

To test the full pipeline without measured images, run the demo. It generates 72 small synthetic fringe images and saves the results separately in `results/demo_<timestamp>/`.

```bash
python run.py demo
```

Run the unit tests with the following command.

```bash
python -m unittest discover -s tests -v
```
