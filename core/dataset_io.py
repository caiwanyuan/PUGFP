"""Validated raw DoFP input and ROI provenance for a single measurement run.

Required config fields: dataset_dir, output_dir. Relative paths are resolved
against the JSON config directory. Optional roi_file defaults to
<output_dir>/rois.npz. Only 3 x 12 patterns with periods 24/26/28 are supported.
This module never crops, demosaics, registers, rescales or overwrites raw data.
Angle labels follow the user's top-down BMP extraction code, not a new hardware
polarization calibration. Relabeling leaves raw-data and ROI identity unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .polarization_layout import layout_metadata, normalize_channel


def _resolve(value, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _numbered_bmps(folder: Path, count: int) -> list[Path]:
    if not folder.is_dir():
        raise NotADirectoryError(f"找不到原始图目录: {folder}")
    numbered = {}
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() != ".bmp":
            continue
        match = re.search(r"(\d+)$", path.stem)
        if match is None:
            raise ValueError(f"BMP文件名必须以数字编号结束，例如 frame-001.bmp: {path.name}")
        index = int(match.group(1))
        if index in numbered:
            raise ValueError(f"尾部数字编号重复: {numbered[index].name} / {path.name}")
        numbered[index] = path
    if len(numbered) != count:
        raise ValueError(f"{folder} 应包含恰好 {count} 张BMP，实际 {len(numbered)} 张；不递归读取子目录")
    return [numbered[index] for index in sorted(numbered)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path) -> dict:
    """Load JSON, resolve paths, validate the complete dataset, and attach manifest.

    Returns Path values for dataset_dir/output_dir/roi_file/config_path;
    raw_shape and channel_shape are (height, width) tuples. manifest is JSON
    serializable. discover_frames(cfg) returns the validated ordered Path list.
    """
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8-sig") as handle:
        cfg = json.load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("配置文件最外层必须为JSON对象")
    for key in ("dataset_dir", "output_dir"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"配置需要非空字符串 {key}")
        cfg[key] = _resolve(cfg[key], config_path.parent)
    dataset, output = cfg["dataset_dir"], cfg["output_dir"]
    if not dataset.is_dir():
        raise NotADirectoryError(f"dataset_dir 不存在: {dataset}")
    if dataset == output or dataset in output.parents or output in dataset.parents:
        raise ValueError("dataset_dir与output_dir必须分开，不能相同或相互包含")
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"output_dir 已存在但不是目录: {output}")
    cfg["config_path"] = config_path
    cfg.setdefault("layout", "sequence")
    cfg.setdefault("exposure_mode", "dual")
    cfg.setdefault("n_steps", 12)
    cfg.setdefault("periods", [24.0, 26.0, 28.0])
    defaults = {"phase_step_sign": 1, "b_min": 2.0, "saturation_threshold": 255.0,
        "lower_threshold": 0.0, "noise_sigma_dn": None, "projector_span": None,
        "coordinate_origin": 0.0, "risk_threshold": 0.001, "branch_guard_sigma": 3.0,
        "keep_cache": False, "primary_channel": "I0", "standard_flatness_um": 2.0,
        "standard_flatness_source": "user_specification"}
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    if cfg["layout"] not in ("sequence", "low_high"):
        raise ValueError("layout只能为 sequence 或 low_high")
    if cfg["exposure_mode"] not in ("single", "dual"):
        raise ValueError("exposure_mode只能为 single 或 dual")
    if isinstance(cfg["n_steps"], bool) or not isinstance(cfg["n_steps"], int) or cfg["n_steps"] != 12:
        raise ValueError("当前便携包仅支持每频12步")
    try:
        periods = tuple(float(value) for value in cfg["periods"])
    except (TypeError, ValueError) as error:
        raise ValueError("periods应为[24,26,28]") from error
    if periods != (24.0, 26.0, 28.0):
        raise ValueError("当前便携包仅支持按采集顺序[24,26,28]，不可仅修改周期字段")
    cfg["periods"] = periods
    if isinstance(cfg["phase_step_sign"], bool) or cfg["phase_step_sign"] not in (-1, 1):
        raise ValueError("phase_step_sign必须为+1或-1")
    for key in ("b_min", "lower_threshold", "saturation_threshold", "coordinate_origin",
                "risk_threshold", "branch_guard_sigma"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not np.isfinite(cfg[key]):
            raise ValueError(f"{key}必须为有限数值")
    if cfg["b_min"] < 0 or cfg["branch_guard_sigma"] < 0:
        raise ValueError("b_min与branch_guard_sigma不能为负数")
    if not 0 <= cfg["lower_threshold"] < cfg["saturation_threshold"] <= 255:
        raise ValueError("灰度阈值需满足0<=lower_threshold<saturation_threshold<=255")
    if not 0 < cfg["risk_threshold"] < 1:
        raise ValueError("risk_threshold必须在(0,1)内")
    if cfg["projector_span"] is not None and (not isinstance(cfg["projector_span"], (int, float))
            or not np.isfinite(cfg["projector_span"]) or not 0 < cfg["projector_span"] <= 2184):
        raise ValueError("projector_span必须为null或(0,2184]内的数值")
    if cfg["noise_sigma_dn"] is not None and (not isinstance(cfg["noise_sigma_dn"], (int, float))
            or isinstance(cfg["noise_sigma_dn"], bool) or not np.isfinite(cfg["noise_sigma_dn"])
            or cfg["noise_sigma_dn"] <= 0):
        raise ValueError("noise_sigma_dn必须为null或实测的正数标准差，单位DN")
    if not isinstance(cfg["keep_cache"], bool):
        raise ValueError("keep_cache必须为true或false")
    # C00/C01/C10/C11 remain accepted aliases for old configuration files.
    # normalize_channel maps them by native position, not by sorted angle.
    cfg["primary_channel"] = normalize_channel(cfg["primary_channel"])
    cfg["polarization_layout"] = layout_metadata()
    cfg["angle_mapping_status"] = "user_extraction_code"
    cfg["hardware_angle_calibration_verified"] = False
    if cfg["layout"] == "low_high" and cfg["exposure_mode"] != "dual":
        raise ValueError("low_high布局用于双曝光；单曝光请用sequence布局并指定36张所在目录")
    roi_value = cfg.get("roi_file")
    cfg["roi_file"] = _resolve(roi_value, config_path.parent) if roi_value else output / "rois.npz"
    if cfg["roi_file"].suffix.lower() != ".npz":
        raise ValueError("roi_file必须为.npz文件")
    if cfg["roi_file"] in (config_path, dataset, output):
        raise ValueError("ROI路径与配置或目录冲突")
    discover_frames(cfg)
    return cfg


def discover_frames(cfg: dict) -> list[Path]:
    """Validate/sort 72 dual or 36 single raw L8 frames, and attach SHA256 identity.

    sequence: ascending numeric suffix, low36 then high36 in dual mode.
    low_high: each subfolder has 36 frames and matching numeric IDs.
    Filenames need not start at 1; actual frequency/step identities follow this
    ordered list and must match the projection acquisition order.
    """
    if "_validated_frames" in cfg:
        frames = list(cfg["_validated_frames"])
        current = [(p.stat().st_size, p.stat().st_mtime_ns) for p in frames]
        if current != cfg["_validated_stats"]:
            raise ValueError("配置读取后原始图已变化，请重新读取配置并重新生成ROI")
        return frames
    dataset = Path(cfg["dataset_dir"])
    dual = cfg.get("exposure_mode", "dual") == "dual"
    if cfg.get("layout", "sequence") == "sequence":
        frames = _numbered_bmps(dataset, 72 if dual else 36)
    else:
        low, high = _numbered_bmps(dataset / "low", 36), _numbered_bmps(dataset / "high", 36)
        ids = lambda paths: [int(re.search(r"(\d+)$", p.stem).group(1)) for p in paths]
        if ids(low) != ids(high):
            raise ValueError("low_high布局要求low和high尾部编号一一对应；如连续编号请改用sequence布局")
        frames = low + high
    shape = None
    manifest = []
    exposure_labels = ("low", "high") if dual else ("single",)
    for i, frame in enumerate(frames):
        with Image.open(frame) as image:
            if image.mode != "L":
                raise ValueError(f"需要原始8bit单通道DoFP BMP，实际mode={image.mode}: {frame}")
            image.load()
            this_shape = (image.height, image.width)
        if not this_shape[0] or not this_shape[1] or any(v % 2 for v in this_shape):
            raise ValueError(f"原始图宽高必须为非零偶数: {frame.name}, shape={this_shape}")
        if shape is None:
            shape = this_shape
        elif this_shape != shape:
            raise ValueError(f"原始图尺寸不一致: {frame.name}, {this_shape} != {shape}")
        position = i % 36
        manifest.append({"relative_path": frame.relative_to(dataset).as_posix(),
            "sha256": _sha256(frame), "exposure": exposure_labels[i // 36],
            "group": position // 12 + 1, "step": position % 12 + 1,
            "period": float(cfg["periods"][position // 12])})
    # This identity deliberately excludes channel display labels/mapping
    # provenance: the user's confirmed labels do not change pixels or ROI grid.
    # Preserve schema_version and the exact existing identity fields so ROIs
    # made before the angle labels were supplied remain valid on the same data.
    identity = {"schema_version": 1, "layout": cfg["layout"],
        "exposure_mode": cfg["exposure_mode"], "periods": list(cfg["periods"]),
        "n_steps": 12, "raw_shape": shape, "manifest": manifest}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                            separators=(",", ":")).encode("utf-8")).hexdigest()
    cfg.update(raw_shape=shape, channel_shape=(shape[0] // 2, shape[1] // 2),
        input_fingerprint=fingerprint, manifest=manifest, exposure_labels=exposure_labels)
    cfg["frame_groups"] = [{"exposure": manifest[start]["exposure"],
        "group": manifest[start]["group"], "period": manifest[start]["period"],
        "first_file": manifest[start]["relative_path"],
        "last_file": manifest[start + 11]["relative_path"]} for start in range(0, len(frames), 12)]
    cfg["_validated_frames"] = tuple(frames)
    cfg["_validated_stats"] = [(p.stat().st_size, p.stat().st_mtime_ns) for p in frames]
    return frames
