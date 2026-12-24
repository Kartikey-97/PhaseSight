"""Physical perturbation & operating-boundary Disturbance Lab driving the full metrology pipeline."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import gc
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from phasesight.virtual_sensors.models import CameraCalibration, VirtualSensorSpec


@dataclass(frozen=True)
class DisturbanceConfig:
    """Physical camera, optical, illumination, and timing perturbation parameters."""

    camera_shake_px: float = 0.0
    camera_roll_deg: float = 0.0
    blur_sigma_px: float = 0.0
    lighting_flicker_amp: float = 0.0
    frame_drop_rate: float = 0.0
    rolling_shutter_row_us: float | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if not math.isfinite(self.camera_shake_px) or self.camera_shake_px < 0.0:
            raise ValueError(f"camera_shake_px must be >= 0, got {self.camera_shake_px}")
        if not math.isfinite(self.camera_roll_deg) or self.camera_roll_deg < 0.0:
            raise ValueError(f"camera_roll_deg must be >= 0, got {self.camera_roll_deg}")
        if not math.isfinite(self.blur_sigma_px) or self.blur_sigma_px < 0.0:
            raise ValueError(f"blur_sigma_px must be >= 0, got {self.blur_sigma_px}")
        if not math.isfinite(self.lighting_flicker_amp) or self.lighting_flicker_amp < 0.0:
            raise ValueError(f"lighting_flicker_amp must be >= 0, got {self.lighting_flicker_amp}")
        if not math.isfinite(self.frame_drop_rate) or not (0.0 <= self.frame_drop_rate <= 0.90):
            raise ValueError(f"frame_drop_rate must be in [0, 0.90], got {self.frame_drop_rate}")
        if self.rolling_shutter_row_us is not None and (
            not math.isfinite(self.rolling_shutter_row_us) or self.rolling_shutter_row_us <= 0.0
        ):
            raise ValueError(
                f"rolling_shutter_row_us must be positive or None, got {self.rolling_shutter_row_us}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_shake_px": float(self.camera_shake_px),
            "camera_roll_deg": float(self.camera_roll_deg),
            "blur_sigma_px": float(self.blur_sigma_px),
            "lighting_flicker_amp": float(self.lighting_flicker_amp),
            "frame_drop_rate": float(self.frame_drop_rate),
            "rolling_shutter_row_us": (
                float(self.rolling_shutter_row_us) if self.rolling_shutter_row_us is not None else None
            ),
            "seed": int(self.seed),
        }


@dataclass(frozen=True)
class DisturbanceExperimentResult:
    """Before-vs-after metrology validity, tracking fidelity, and ML gate behavior under disturbance."""

    config: DisturbanceConfig
    baseline_validity_state: str
    perturbed_validity_state: str
    baseline_reasons: list[str]
    perturbed_reasons: list[str]
    baseline_permitted_analyses: list[str]
    perturbed_permitted_analyses: list[str]
    baseline_valid_frame_fraction: float
    perturbed_valid_frame_fraction: float
    baseline_dominant_freq_hz: float | None
    perturbed_dominant_freq_hz: float | None
    freq_error_hz: float | None
    rms_error_px: float | None
    layer2_ml_status: str
    baseline_layer2_ml_status: str
    frames_kept: int
    frames_total: int
    preview_corrupted_jpeg_b64: str
    perturbed_mean_zncc: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize disturbance experiment outcome to JSON-safe dictionary."""
        return {
            "config": self.config.to_dict(),
            "baseline_validity_state": self.baseline_validity_state,
            "perturbed_validity_state": self.perturbed_validity_state,
            "baseline_reasons": list(self.baseline_reasons),
            "perturbed_reasons": list(self.perturbed_reasons),
            "baseline_permitted_analyses": list(self.baseline_permitted_analyses),
            "perturbed_permitted_analyses": list(self.perturbed_permitted_analyses),
            "baseline_valid_frame_fraction": float(self.baseline_valid_frame_fraction),
            "perturbed_valid_frame_fraction": float(self.perturbed_valid_frame_fraction),
            "perturbed_mean_zncc": (
                float(self.perturbed_mean_zncc) if self.perturbed_mean_zncc is not None else None
            ),
            "baseline_dominant_freq_hz": (
                float(self.baseline_dominant_freq_hz) if self.baseline_dominant_freq_hz is not None else None
            ),
            "perturbed_dominant_freq_hz": (
                float(self.perturbed_dominant_freq_hz) if self.perturbed_dominant_freq_hz is not None else None
            ),
            "freq_error_hz": float(self.freq_error_hz) if self.freq_error_hz is not None else None,
            "rms_error_px": float(self.rms_error_px) if self.rms_error_px is not None else None,
            "layer2_ml_status": self.layer2_ml_status,
            "baseline_layer2_ml_status": self.baseline_layer2_ml_status,
            "frames_kept": int(self.frames_kept),
            "frames_total": int(self.frames_total),
            "preview_corrupted_jpeg_b64": self.preview_corrupted_jpeg_b64,
        }


@dataclass(frozen=True)
class OperatingBoundaryPoint:
    """Single point on a swept Disturbance Lab operating boundary curve."""

    param_value: float
    perturbed_validity_state: str
    layer2_ml_status: str
    valid_frame_fraction: float
    rms_error_px: float | None
    freq_error_hz: float | None
    mean_valid_zncc: float | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_value": float(self.param_value),
            "perturbed_validity_state": self.perturbed_validity_state,
            "layer2_ml_status": self.layer2_ml_status,
            "valid_frame_fraction": float(self.valid_frame_fraction),
            "mean_valid_zncc": float(self.mean_valid_zncc) if self.mean_valid_zncc is not None else None,
            "rms_error_px": float(self.rms_error_px) if self.rms_error_px is not None else None,
            "freq_error_hz": float(self.freq_error_hz) if self.freq_error_hz is not None else None,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class OperatingBoundaryCurve:
    """Reproducible degradation & validity transition sweep over one DisturbanceConfig field."""

    param_name: str
    points: list[OperatingBoundaryPoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_name": self.param_name,
            "points": [p.to_dict() for p in self.points],
        }


def _primary_target_freq_and_valid_frac(mesh_res: Mapping[str, Any]) -> tuple[float | None, float, float | None]:
    targets = [s for s in (mesh_res.get("sensors") or []) if s.get("spec", {}).get("role") == "TARGET"]
    if not targets:
        return None, 0.0, None
    valid_fracs = [float(s.get("valid_frame_fraction") or 0.0) for s in targets]
    mean_vf = float(np.mean(valid_fracs))
    znccs = [float(s["mean_valid_zncc"]) for s in targets if s.get("mean_valid_zncc") is not None]
    mean_zncc = float(np.mean(znccs)) if znccs else None

    best_f: float | None = None
    best_rms = -1.0
    for s in targets:
        for ax_key in ("x_axis", "y_axis"):
            ax = s.get(ax_key)
            if not isinstance(ax, dict):
                continue
            f_dom = ax.get("dominant_frequency_hz")
            rms = float(ax.get("rms_displacement_px") or 0.0)
            if f_dom is not None and math.isfinite(float(f_dom)) and float(f_dom) > 0.0 and rms > best_rms:
                best_rms = rms
                best_f = float(f_dom)
    return best_f, mean_vf, mean_zncc


def _compute_trace_rms_error(
    base_res: Mapping[str, Any],
    pert_res: Mapping[str, Any],
) -> float | None:
    base_comp = base_res.get("ego_compensated_px")
    pert_comp = pert_res.get("ego_compensated_px")
    base_ts_obj = base_res.get("timeseries")
    pert_ts_obj = pert_res.get("timeseries")
    if base_comp is None or pert_comp is None or base_ts_obj is None or pert_ts_obj is None:
        return None

    t_base = np.asarray(base_ts_obj.timestamps_s, dtype=np.float64)
    t_pert = np.asarray(pert_ts_obj.timestamps_s, dtype=np.float64)
    if base_comp.shape[0] == 0 or pert_comp.shape[0] != base_comp.shape[0] or len(t_base) < 2 or len(t_pert) < 2:
        return None

    sq_errs: list[float] = []
    for ti in range(base_comp.shape[0]):
        vm_b = np.all(np.isfinite(base_comp[ti]), axis=1)
        vm_p = np.all(np.isfinite(pert_comp[ti]), axis=1)
        if int(np.sum(vm_b)) < 8 or int(np.sum(vm_p)) < 8:
            continue
        b_mean = np.mean(base_comp[ti, vm_b], axis=0)
        p_mean = np.mean(pert_comp[ti, vm_p], axis=0)
        bx = np.interp(t_pert[vm_p], t_base[vm_b], base_comp[ti, vm_b, 0] - b_mean[0])
        by = np.interp(t_pert[vm_p], t_base[vm_b], base_comp[ti, vm_b, 1] - b_mean[1])
        px = (pert_comp[ti, vm_p, 0] - p_mean[0]) - bx
        py = (pert_comp[ti, vm_p, 1] - p_mean[1]) - by
        sq_errs.extend((px * px + py * py).tolist())

    if not sq_errs:
        return None
    return float(np.sqrt(np.mean(sq_errs)))


def _read_video_frames(
    video_path: Path,
    fps_override: float | None,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], float, bool]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Disturbance Lab: {video_path}")
    fps_meta = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = float(fps_override) if (fps_override is not None and fps_override > 0.0) else (fps_meta if fps_meta > 0.0 else 60.0)
    limit = int(max_frames) if (max_frames is not None and int(max_frames) >= 32) else None
    frames: list[np.ndarray] = []
    truncated = False
    try:
        while True:
            if limit is not None and len(frames) >= limit:
                # Peek one frame to check whether source video extends beyond cap
                has_more, _ = cap.read()
                truncated = bool(has_more)
                break
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if fr.ndim == 3:
                fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            frames.append(fr)
    finally:
        cap.release()
    if len(frames) < 32:
        raise RuntimeError(f"Disturbance Lab requires >= 32 video frames, got {len(frames)}")
    return frames, fps, truncated


def _write_lossless_or_mjpg(dest_dir: Path, stem: str, frames: Sequence[np.ndarray], fps: float) -> Path:
    h, w = frames[0].shape[:2]
    for ext, fourcc_str in ((".avi", "HFYU"), (".avi", "FFV1"), (".avi", "MJPG")):
        out_path = dest_dir / f"{stem}{ext}"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w, h), True)
        if writer.isOpened():
            try:
                for fr in frames:
                    writer.write(fr)
            finally:
                writer.release()
            return out_path
    raise RuntimeError("Failed to initialize VideoWriter for Disturbance Lab clip")


def _compute_baseline_for_frames(
    source_video: Path,
    frames_src: Sequence[np.ndarray],
    fps: float,
    truncated: bool,
    sensors: Sequence[VirtualSensorSpec],
    *,
    nperseg: int,
    exposure_us: float | None,
    calibration: CameraCalibration | None,
    nominal_rpm: float | None,
) -> tuple[Mapping[str, Any], Any]:
    from phasesight.diagnostics import run_two_layer_diagnostics
    from phasesight.video import analyse_video_mesh

    eff_nperseg = min(nperseg, max(32, len(frames_src) // 2)) if len(frames_src) < nperseg else nperseg
    base_res = analyse_video_mesh(
        source_video if not truncated else None,
        sensors,
        frames_override=frames_src,
        fps_override=fps,
        nperseg=eff_nperseg,
        shutter_mode="GLOBAL",
        exposure_us=exposure_us,
        calibration=calibration,
        nominal_rpm=nominal_rpm,
    )
    return base_res, run_two_layer_diagnostics(base_res, nominal_rpm=nominal_rpm)


def run_disturbance_experiment(
    video_path: str | Path,
    sensors: Sequence[VirtualSensorSpec],
    config: DisturbanceConfig,
    *,
    calibration: CameraCalibration | None = None,
    baseline_result: Mapping[str, Any] | None = None,
    baseline_diag: Any | None = None,
    fps_override: float | None = None,
    nperseg: int = 128,
    nominal_rpm: float | None = None,
    exposure_us: float | None = 500.0,
    max_frames: int | None = None,
    _preloaded_frames: tuple[list[np.ndarray], float, bool] | None = None,
) -> DisturbanceExperimentResult:
    """Apply real image/timing perturbations to video frames and evaluate full metrology + ML gating."""
    from phasesight.diagnostics import run_two_layer_diagnostics
    from phasesight.video import analyse_video_mesh

    v_path = Path(video_path)
    if _preloaded_frames is not None:
        frames_src, fps, truncated = _preloaded_frames
    else:
        frames_src, fps, truncated = _read_video_frames(v_path, fps_override, max_frames=max_frames)
    n_total = len(frames_src)
    h, w = frames_src[0].shape[:2]
    rng = np.random.default_rng(int(config.seed))

    if baseline_result is None or baseline_diag is None:
        base_res, base_diag_obj = _compute_baseline_for_frames(
            v_path,
            frames_src,
            fps,
            truncated,
            sensors,
            nperseg=nperseg,
            exposure_us=exposure_us,
            calibration=calibration,
            nominal_rpm=nominal_rpm,
        )
    else:
        base_res = baseline_result
        base_diag_obj = baseline_diag

    # Determine surviving frame indices under dropped-frame simulation (keep frame 0 + >= 32 frames)
    if config.frame_drop_rate > 0.0:
        keep_mask = np.ones(n_total, dtype=bool)
        drop_draws = rng.random(n_total) < float(config.frame_drop_rate)
        drop_draws[0] = False
        keep_mask = ~drop_draws
        min_keep = min(n_total, max(34, int(math.ceil(0.1 * n_total))))
        if int(np.sum(keep_mask)) < min_keep:
            dropped = np.flatnonzero(~keep_mask)
            rng.shuffle(dropped)
            for idx in dropped[: min_keep - int(np.sum(keep_mask))]:
                keep_mask[idx] = True
        kept_indices = [int(i) for i in np.flatnonzero(keep_mask)]
    else:
        kept_indices = list(range(n_total))

    kept_timestamps = [float(i) / fps for i in kept_indices]
    n_kept = len(kept_indices)
    mid_target = min(n_kept // 2, max(0, n_kept - 1))
    preview_holder: dict[str, Any] = {"score": -1.0, "frame": None, "mid_frame": None}

    cx_img, cy_img = w / 2.0, h / 2.0
    row_y_norm = np.arange(h, dtype=np.float32)

    def _iter_perturbed_frames():
        for out_i, src_i in enumerate(kept_indices):
            fr = frames_src[src_i].astype(np.float32)
            t_s = kept_timestamps[out_i]

            # 1. Rolling-shutter temporal scanline skew (row-wise continuous sub-frame temporal sampling across frames)
            if config.rolling_shutter_row_us is not None:
                row_f = np.clip(
                    float(src_i) + row_y_norm * float(config.rolling_shutter_row_us) * 1e-6 * fps,
                    0.0,
                    float(n_total - 1),
                )
                i0 = np.floor(row_f).astype(np.int32)
                frac = (row_f - i0).astype(np.float32)
                fr_rs = np.empty_like(fr)
                for u_i0 in np.unique(i0):
                    mask_rows = i0 == u_i0
                    a = frac[mask_rows, None] if fr.ndim == 2 else frac[mask_rows, None, None]
                    idx0 = int(u_i0)
                    idx1 = min(idx0 + 1, n_total - 1)
                    s0 = frames_src[idx0][mask_rows].astype(np.float32)
                    s1 = frames_src[idx1][mask_rows].astype(np.float32)
                    fr_rs[mask_rows] = (1.0 - a) * s0 + a * s1
                fr = fr_rs

            # 2. Defocus blur across frames (including reference k=0 so texture gradient drops physically)
            if config.blur_sigma_px > 0.05:
                sig = float(config.blur_sigma_px)
                fr = cv2.GaussianBlur(fr, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REPLICATE)

            # 3. Camera shake & roll for k >= 1 (multi-frequency sinusoidal + high-freq tremor)
            if src_i >= 1 and (config.camera_shake_px > 0.0 or config.camera_roll_deg > 0.0):
                dx = float(config.camera_shake_px) * (
                    0.75 * math.sin(2.0 * math.pi * 2.9 * t_s) + 0.25 * math.sin(2.0 * math.pi * 11.7 * t_s)
                )
                dy = float(config.camera_shake_px) * (
                    0.65 * math.cos(2.0 * math.pi * 3.7 * t_s) + 0.20 * math.cos(2.0 * math.pi * 13.1 * t_s)
                )
                ang = float(config.camera_roll_deg) * math.sin(2.0 * math.pi * 1.9 * t_s)
                m_aff = cv2.getRotationMatrix2D((cx_img, cy_img), ang, 1.0)
                m_aff[0, 2] += dx
                m_aff[1, 2] += dy
                fr = cv2.warpAffine(
                    fr, m_aff, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
                )
                score_dist = abs(dx) + abs(dy) + abs(ang) * 5.0
            else:
                score_dist = 0.0

            # 4. Illumination flicker modulation
            if src_i >= 1 and config.lighting_flicker_amp > 0.0:
                gain = max(0.05, 1.0 + float(config.lighting_flicker_amp) * math.sin(2.0 * math.pi * 12.0 * t_s))
                fr = fr * gain
                score_dist += abs(gain - 1.0) * 10.0

            fr_u8 = np.clip(np.rint(fr), 0, 255).astype(np.uint8)
            if src_i >= 1 and score_dist > preview_holder["score"]:
                preview_holder["score"] = score_dist
                preview_holder["frame"] = fr_u8.copy()
            if out_i == mid_target:
                preview_holder["mid_frame"] = fr_u8.copy()
            yield fr_u8

    eff_nperseg = min(nperseg, max(32, n_kept // 2)) if n_kept < nperseg else nperseg
    eff_shutter = "ROLLING" if config.rolling_shutter_row_us is not None else "GLOBAL"
    pert_res = analyse_video_mesh(
        None,
        sensors,
        frames_override=_iter_perturbed_frames(),
        fps_override=fps,
        timestamps_override_s=kept_timestamps if config.frame_drop_rate > 0.0 else None,
        nperseg=eff_nperseg,
        shutter_mode=eff_shutter,
        exposure_us=exposure_us,
        row_readout_us=config.rolling_shutter_row_us,
        calibration=calibration,
        nominal_rpm=nominal_rpm,
    )
    if _preloaded_frames is None:
        frames_src = []
    preview_src = (
        preview_holder["frame"]
        if preview_holder["frame"] is not None
        else preview_holder["mid_frame"]
    )
    if preview_src is not None:
        ok_enc, enc_buf = cv2.imencode(
            ".jpg", preview_src, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
        )
        preview_b64 = base64.b64encode(enc_buf.tobytes()).decode("ascii") if ok_enc else ""
    else:
        preview_b64 = ""
    preview_holder.clear()
    pert_diag_obj = run_two_layer_diagnostics(pert_res, nominal_rpm=nominal_rpm)

    base_val = base_res["measurement_validity"]
    pert_val = pert_res["measurement_validity"]
    pert_state = str(pert_val["validity_state"])
    pert_reasons = [str(r) for r in pert_val.get("reasons", [])]

    base_freq, base_vf, _ = _primary_target_freq_and_valid_frac(base_res)
    pert_freq, pert_vf, pert_zncc = _primary_target_freq_and_valid_frac(pert_res)
    f_err = (
        abs(pert_freq - base_freq)
        if (base_freq is not None and pert_freq is not None)
        else None
    )
    rms_err = _compute_trace_rms_error(base_res, pert_res)

    base_ml_status = (
        str(base_diag_obj.layer2_ml.get("status", "UNKNOWN"))
        if base_diag_obj.layer2_ml is not None
        else "UNAVAILABLE"
    )
    pert_ml_status = (
        str(pert_diag_obj.layer2_ml.get("status", "UNKNOWN"))
        if pert_diag_obj.layer2_ml is not None
        else "UNAVAILABLE"
    )

    del pert_res, pert_diag_obj
    gc.collect()
    return DisturbanceExperimentResult(
        config=config,
        baseline_validity_state=str(base_val["validity_state"]),
        perturbed_validity_state=pert_state,
        baseline_reasons=[str(r) for r in base_val.get("reasons", [])],
        perturbed_reasons=pert_reasons,
        baseline_permitted_analyses=[str(a) for a in base_val.get("permitted_analyses", [])],
        perturbed_permitted_analyses=[str(a) for a in pert_val.get("permitted_analyses", [])],
        baseline_valid_frame_fraction=base_vf,
        perturbed_valid_frame_fraction=pert_vf,
        baseline_dominant_freq_hz=base_freq,
        perturbed_dominant_freq_hz=pert_freq,
        freq_error_hz=f_err,
        rms_error_px=rms_err,
        layer2_ml_status=pert_ml_status,
        baseline_layer2_ml_status=base_ml_status,
        frames_kept=len(kept_indices),
        frames_total=n_total,
        preview_corrupted_jpeg_b64=preview_b64,
        perturbed_mean_zncc=pert_zncc,
    )


def run_disturbance_sweep(
    video_path: str | Path,
    sensors: Sequence[VirtualSensorSpec],
    param_name: str,
    values: Sequence[float],
    *,
    base_config: DisturbanceConfig | None = None,
    calibration: CameraCalibration | None = None,
    fps_override: float | None = None,
    nperseg: int = 128,
    nominal_rpm: float | None = None,
    exposure_us: float | None = 500.0,
    max_frames: int | None = None,
) -> OperatingBoundaryCurve:
    """Sweep one DisturbanceConfig field across values to map the VALID -> DEGRADED -> REJECTED curve."""
    base = base_config or DisturbanceConfig()
    valid_fields = {
        "camera_shake_px",
        "camera_roll_deg",
        "blur_sigma_px",
        "lighting_flicker_amp",
        "frame_drop_rate",
        "rolling_shutter_row_us",
    }
    if param_name not in valid_fields:
        raise ValueError(f"Unsupported sweep param '{param_name}'; expected one of {sorted(valid_fields)}")

    # Read and baseline unperturbed clip once for fast sweep comparisons
    v_path = Path(video_path)
    frames_src, fps, truncated = _read_video_frames(v_path, fps_override, max_frames=max_frames)
    cached_base_res, cached_base_diag = _compute_baseline_for_frames(
        v_path,
        frames_src,
        fps,
        truncated,
        sensors,
        nperseg=nperseg,
        exposure_us=exposure_us,
        calibration=calibration,
        nominal_rpm=nominal_rpm,
    )

    points: list[OperatingBoundaryPoint] = []
    for raw_v in values:
        kwargs = base.to_dict()
        if param_name == "rolling_shutter_row_us" and float(raw_v) <= 0.0:
            kwargs[param_name] = None
        else:
            kwargs[param_name] = float(raw_v)
        cfg = DisturbanceConfig(**kwargs)
        exp_res = run_disturbance_experiment(
            v_path,
            sensors,
            cfg,
            calibration=calibration,
            baseline_result=cached_base_res,
            baseline_diag=cached_base_diag,
            fps_override=fps,
            nperseg=nperseg,
            nominal_rpm=nominal_rpm,
            exposure_us=exposure_us,
            max_frames=max_frames,
            _preloaded_frames=(frames_src, fps, truncated),
        )
        points.append(
            OperatingBoundaryPoint(
                param_value=float(raw_v),
                perturbed_validity_state=exp_res.perturbed_validity_state,
                layer2_ml_status=exp_res.layer2_ml_status,
                valid_frame_fraction=exp_res.perturbed_valid_frame_fraction,
                rms_error_px=exp_res.rms_error_px,
                freq_error_hz=exp_res.freq_error_hz,
                mean_valid_zncc=exp_res.perturbed_mean_zncc,
                reasons=list(exp_res.perturbed_reasons),
            )
        )
        del exp_res

    del frames_src, cached_base_res, cached_base_diag
    gc.collect()
    return OperatingBoundaryCurve(param_name=param_name, points=points)
