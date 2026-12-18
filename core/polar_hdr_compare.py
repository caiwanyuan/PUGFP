"""仅保留三频展开、周期校验和级次风险估计。"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.special import erfc

TWO_PI = 2.0 * np.pi


@dataclass
class PhaseConfig:
    periods: tuple = (24.0, 26.0, 28.0)
    n_steps: int = 12
    b_min: float = 2.0
    phase_step_sign: int = 1
    gaussian_kernel: int = 0
    gaussian_sigma: float = 1.0
    reject_saturated: bool = True
    saturation_threshold: int = 255
    coordinate_origin: float = 0.0
    projector_span: object = None
    max_phase_residual_rad: object = None
    plot_row: object = None
    save_mat: bool = True
    save_plots: bool = True
    hdr_selection_scope: str = "per_frequency"
    hdr_midpoint: float = 127.5
    save_high_exposure_baseline: bool = True
    save_polar_comparisons: bool = True
    polar_single_exposure: str = "high"
    polar_channels_registered: bool = False
    roi_filename: object = "roi_mask.png"
    save_selection_comparisons: bool = True
    selection_candidate_sets: tuple = ("polar_single", "polar_hdr")
    selection_noise_mode: str = "residual"
    selection_noise_floor_dn2: float = 1.0/12.0
    selection_noise_calibration: object = None
    selection_max_unwrap_risk: float = 1e-3
    selection_branch_guard_sigma: float = 3.0
    save_candidate_risk_maps: bool = False
    comparison_pair_scope: str = "targeted"


def period_information(config):
    periods = np.asarray(config.periods, dtype=np.float64)
    if periods.shape != (3,) or not np.isfinite(periods).all() or np.any(periods <= 0):
        raise ValueError("periods 必须包含3个不同的有限正数")
    order = np.argsort(periods)
    ordered = periods[order]
    if np.any(np.diff(ordered) <= 0):
        raise ValueError("三个条纹周期不能相同")
    if isinstance(config.n_steps, bool) or not isinstance(config.n_steps, int) or config.n_steps < 3:
        raise ValueError("n_steps 必须是>=3的整数")
    if not np.isfinite(config.b_min) or config.b_min < 0:
        raise ValueError("b_min 必须为非负有限数")
    if config.phase_step_sign not in (-1, 1):
        raise ValueError("phase_step_sign 必须为1或-1")
    if config.gaussian_kernel not in (0, 1):
        raise ValueError("本对比版只允许 gaussian_kernel=0 或1（不滤波），避免跨来源/无效边界污染")
    if not np.isfinite(config.gaussian_sigma) or config.gaussian_sigma <= 0:
        raise ValueError("gaussian_sigma 必须为有限正数")
    if not np.isfinite(config.saturation_threshold) or not 0 < config.saturation_threshold <= 255:
        raise ValueError("saturation_threshold 必须在(0,255]内")
    if not np.isfinite(config.coordinate_origin):
        raise ValueError("coordinate_origin 必须为有限数")
    if config.hdr_selection_scope not in ("per_frequency", "all_frequencies"):
        raise ValueError("hdr_selection_scope 必须为 per_frequency 或 all_frequencies")
    if not np.isfinite(config.hdr_midpoint) or not 0 <= config.hdr_midpoint <= 255:
        raise ValueError("hdr_midpoint 必须在[0,255]内")
    if config.polar_single_exposure not in ("low", "high"):
        raise ValueError("polar_single_exposure 必须为 low 或 high")
    for key in ("save_high_exposure_baseline", "save_polar_comparisons", "polar_channels_registered",
                "save_selection_comparisons", "save_candidate_risk_maps"):
        if not isinstance(getattr(config, key), bool):
            raise ValueError(key + " 必须是 bool")
    if config.comparison_pair_scope not in ("targeted", "all"):
        raise ValueError("comparison_pair_scope 必须为 targeted 或 all")
    if not isinstance(config.selection_candidate_sets, (tuple, list)) or any(
            name not in ("polar_single", "polar_hdr") for name in config.selection_candidate_sets):
        raise ValueError("selection_candidate_sets 只能包含 polar_single/polar_hdr")
    if len(set(config.selection_candidate_sets)) != len(config.selection_candidate_sets):
        raise ValueError("selection_candidate_sets 不允许重复")
    if config.save_selection_comparisons and config.selection_candidate_sets:
        _validate_selection_config(config)
    if config.roi_filename is not None:
        if not isinstance(config.roi_filename, str) or not config.roi_filename:
            raise ValueError("roi_filename 必须为样本内文件名或None")
        if Path(config.roi_filename).name != config.roi_filename:
            raise ValueError("roi_filename 仅接受文件名，不接受绝对路径或子目录")
    frequencies = 1.0 / ordered
    f12, f23 = frequencies[0] - frequencies[1], frequencies[1] - frequencies[2]
    signed_f123 = f12 - f23
    f123 = abs(signed_f123)
    if f123 <= np.finfo(float).eps * frequencies[0] * 16:
        raise ValueError("两次差频后频率为零/过小")
    if f123 >= min(f12, f23):
        raise ValueError("周期组合不能形成逐级增大的合成周期")
    T123 = 1.0 / f123
    if config.projector_span is not None:
        if not np.isfinite(config.projector_span) or not 0 < config.projector_span <= T123:
            raise ValueError("projector_span 必须为正数且不超过 T123")
    if config.max_phase_residual_rad is not None:
        if not np.isfinite(config.max_phase_residual_rad) or not 0 < config.max_phase_residual_rad <= np.pi:
            raise ValueError("max_phase_residual_rad 必须在(0,pi]内")
    return {"order": order, "sorted_periods": ordered, "T12": 1.0/f12,
            "T23": 1.0/f23, "T123": T123,
            "difference_sign": 1.0 if signed_f123 > 0 else -1.0,
            "reference_period": float(ordered[0])}


def _validate_selection_config(config):
    if config.selection_noise_mode not in ("residual", "calibrated"):
        raise ValueError("selection_noise_mode 必须为 residual 或 calibrated")
    if config.n_steps <= 3:
        raise ValueError("新选择模型需要 n_steps>3：残差自由度N-3，且三步散粒噪声方差不能使用当前简式")
    if not np.isfinite(config.selection_noise_floor_dn2) or config.selection_noise_floor_dn2 < 0:
        raise ValueError("selection_noise_floor_dn2 必须为非负有限数")
    if not np.isfinite(config.selection_max_unwrap_risk) or not 0 <= config.selection_max_unwrap_risk <= 1:
        raise ValueError("selection_max_unwrap_risk 必须在[0,1]内")
    if not np.isfinite(config.selection_branch_guard_sigma) or config.selection_branch_guard_sigma < 0:
        raise ValueError("selection_branch_guard_sigma 必须为非负有限数")
    if config.selection_noise_mode == "calibrated" and not isinstance(config.selection_noise_calibration, dict):
        raise ValueError("calibrated 模式需要实际测得的 selection_noise_calibration 字典")


def unwrap_risk_diagnostics(phase_variance, wrapped, config):
    """局部独立高斯、低偏差近似下的两级取整风险代理；输入三频按采集顺序。

    risk_pass 同时包含尾概率阈值与经验粗分支边界保护。U 条件于粗分支正确，
    不包含系统误差或分支错误的严格概率；branch guard 也不是概率上界。
    """
    info = period_information(config)
    variance, phase = np.asarray(phase_variance, dtype=np.float64), np.asarray(wrapped, dtype=np.float64)
    if variance.ndim != 3 or variance.shape[0] != 3 or phase.shape != variance.shape:
        raise ValueError("phase_variance 与 wrapped 必须为同尺寸(3,H,W)数组")
    if np.any(np.isfinite(variance) & (variance < 0)):
        raise ValueError("相位方差不能为负数")
    good = np.isfinite(variance).all(axis=0) & np.isfinite(phase).all(axis=0)
    v = np.where(np.isfinite(variance), variance, 0.0)[info["order"]]
    p1, p2, p3 = phase[info["order"]]
    r, t, s = info["T123"]/info["T12"], info["T12"]/info["reference_period"], info["difference_sign"]
    a = np.array([s*r-1.0, 1.0-2.0*s*r, s*r])
    b = np.array([t-1.0, -t, 0.0])
    round1 = np.where(good, np.sum(a[:, None, None]**2*v, axis=0), np.inf)
    round2 = np.where(good, np.sum(b[:, None, None]**2*v, axis=0), np.inf)
    def tail(value):
        ratio = np.full(value.shape, np.inf)
        np.divide(np.pi, np.sqrt(2.0*value), out=ratio, where=value > 0)
        return erfc(ratio)
    risk = np.minimum(1.0, tail(round1)+tail(round2))
    phase123 = np.mod(s*(p1-2.0*p2+p3), TWO_PI)
    u = np.mod(phase123-TWO_PI*config.coordinate_origin/info["T123"], TWO_PI)
    margin = np.minimum(u, TWO_PI-u)
    sigma123 = np.sqrt(v[0]+4.0*v[1]+v[2])
    standardized_margin = np.zeros(margin.shape)
    np.divide(margin, sigma123, out=standardized_margin, where=good & (sigma123 > 0))
    standardized_margin[good & (sigma123 == 0) & (margin > 0)] = np.inf
    tail_pass = good & (risk <= config.selection_max_unwrap_risk)
    guard_pass = good & ((config.selection_branch_guard_sigma == 0) |
                         (standardized_margin >= config.selection_branch_guard_sigma))
    return {"round1_variance": round1, "round2_variance": round2,
            "unwrap_risk": risk, "branch_margin_sigma": standardized_margin,
            "tail_risk_pass": tail_pass, "branch_guard_pass": guard_pass,
            "risk_pass": tail_pass & guard_pass, "round1_coefficients": a, "round2_coefficients": b}


def unwrap_three_frequency(wrapped, config):
    info = period_information(config)
    phases = np.asarray(wrapped, dtype=np.float64)
    if phases.ndim != 3 or phases.shape[0] != 3 or not np.isfinite(phases).all():
        raise ValueError("wrapped 必须是有限的(3,H,W)数组")
    p1, p2, p3 = phases[info["order"]]
    p12, p23 = np.mod(p1-p2, TWO_PI), np.mod(p2-p3, TWO_PI)
    p123 = np.mod(info["difference_sign"]*(p12-p23), TWO_PI)
    origin, T123 = config.coordinate_origin, info["T123"]
    coarse = origin+np.mod(p123-TWO_PI*origin/T123, TWO_PI)*T123/TWO_PI
    k12 = np.rint((TWO_PI*coarse/info["T12"]-p12)/TWO_PI)
    phase12_absolute = p12+TWO_PI*k12
    fringe_order = np.rint((phase12_absolute*info["T12"]/info["reference_period"]-p1)/TWO_PI)
    phase_absolute = p1+TWO_PI*fringe_order
    coordinate = phase_absolute*info["reference_period"]/TWO_PI
    residual = np.zeros_like(coordinate)
    for phase, period in zip(phases, config.periods):
        error = np.abs(np.angle(np.exp(1j*(phase-TWO_PI*coordinate/period))))
        residual = np.maximum(residual, error)
    return {"phase_absolute": phase_absolute, "projector_coordinate": coordinate,
            "phase_normalized": (coordinate-origin)/T123, "fringe_order": fringe_order,
            "phase12_wrapped": p12, "phase23_wrapped": p23, "phase123_wrapped": p123,
            "phase12_absolute": phase12_absolute, "phase_residual_rad": residual,
            "period_info": info}
