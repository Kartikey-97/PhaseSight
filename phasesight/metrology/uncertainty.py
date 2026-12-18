"""JCGM 100/102 covariance propagation, metrology validity gating, and kinematic uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np
from scipy import signal, stats

from phasesight.calibration.jacobian import (
    compute_local_jacobian,
    estimate_homography_scale_uncertainty,
)
from phasesight.metrology.validity import (
    CROSS_PHASE,
    ML_DIAGNOSTICS,
    ODS,
    OMA_FDD,
    PHYSICAL_DISPLACEMENT,
    PHYSICAL_VELOCITY,
    PIXEL_SPECTRUM,
    REASON_CALIBRATION_REPROJECTION_EXCEEDED,
    REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED,
    REASON_CONTAMINATED_ANCHOR,
    REASON_DEGRADED_PARALLAX_UNVERIFIED,
    REASON_DROPPED_FRAMES_EXCESSIVE,
    REASON_EXCESSIVE_CAMERA_ROLL,
    REASON_EXCESSIVE_CAMERA_SHAKE,
    REASON_EXPOSURE_UNQUANTIFIED,
    REASON_FUNDAMENTAL_ABOVE_NYQUIST,
    REASON_INSUFFICIENT_ANCHORS,
    REASON_INSUFFICIENT_BANDWIDTH,
    REASON_NO_VALID_SENSORS,
    REASON_PARALLAX_EXCEEDS_SNR,
    REASON_PIXEL_ONLY_UNCALIBRATED,
    REASON_REJECTED_LOW_TEXTURE,
    REASON_REJECTED_SATURATED,
    REASON_ROLLING_SHUTTER_PHASE_GATED,
    REASON_ROLLING_SHUTTER_UNQUANTIFIED,
    REASON_TIMESTAMP_JITTER_EXCESSIVE,
    REASON_TRACKING_CORRELATION_LOW,
    REASON_UNOBSERVABLE_APERTURE,
    REASON_UNQUANTIFIED_PERSPECTIVE,
    FrequencyEnvelope,
    MeasurementValidity,
    UncertaintyBudget,
)
from phasesight.virtual_sensors.models import (
    AcquisitionMetadata,
    CameraCalibration,
    VirtualSensorSpec,
)
from phasesight.virtual_sensors.selector import (
    TEXTURE_REJECTED_LOW_TEXTURE,
    TEXTURE_REJECTED_SATURATED,
    TextureScore,
)

if TYPE_CHECKING:
    from phasesight.ego_motion.compensator import EgoMotionResult
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries


STANDARD_GRAVITY_MM_S2: float = 9806.65


@dataclass(frozen=True)
class RatioUncertaintyResult:
    """Result of propagating shared and independent uncertainty into A_i / A_j."""

    ratio: float
    u_ratio: float
    rel_uncertainty: float
    single_channel_i_rel_unc: float
    single_channel_j_rel_unc: float

    def to_dict(self) -> dict[str, float]:
        return {
            "ratio": self.ratio,
            "u_ratio": self.u_ratio,
            "rel_uncertainty": self.rel_uncertainty,
            "single_channel_i_rel_unc": self.single_channel_i_rel_unc,
            "single_channel_j_rel_unc": self.single_channel_j_rel_unc,
        }


@dataclass(frozen=True)
class ExposureCorrectionResult:
    """Result of bounded exposure sinc(f * T_exp) deconvolution."""

    corrected_amplitude: float
    corrected_uncertainty: float
    attenuation_factor: float
    correction_scale: float
    f_cutoff_hz: float


@dataclass(frozen=True)
class DerivedKinematicsResult:
    """Uncertainty-propagated derived velocity or acceleration with SNR gating."""

    quantity: Literal["velocity_mm_s", "acceleration_mm_s2", "acceleration_g"]
    value: float | None
    u_value: float | None
    rel_uncertainty: float | None
    suppressed: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantity": self.quantity,
            "value": self.value,
            "u_value": self.u_value,
            "rel_uncertainty": self.rel_uncertainty,
            "suppressed": self.suppressed,
            "reason": self.reason,
        }


def propagate_amplitude_ratio_uncertainty(
    amp_i: float,
    amp_j: float,
    u_ind_i: float,
    u_ind_j: float,
    u_shared_rel: float,
) -> RatioUncertaintyResult:
    """Propagate covariance Sigma_A into R = A_i / A_j via grad_g^T Sigma_A grad_g.

    Demonstrates exact cancellation of shared multiplicative calibration scale
    uncertainty u_shared_rel when comparing spatial amplitudes from the same plane.
    """
    a_i = float(amp_i)
    a_j = float(amp_j)
    ui = float(u_ind_i)
    uj = float(u_ind_j)
    us = float(u_shared_rel)
    if not all(math.isfinite(v) for v in (a_i, a_j, ui, uj, us)):
        raise ValueError("All inputs to propagate_amplitude_ratio_uncertainty must be finite")
    if a_i < 0.0 or a_j <= 0.0 or ui < 0.0 or uj < 0.0 or us < 0.0:
        raise ValueError("Amplitudes and uncertainties must be non-negative (with amp_j > 0)")

    ratio = a_i / a_j
    cov_ij = (us * us) * a_i * a_j
    sigma_a = np.array(
        [
            [ui * ui + (us * a_i) ** 2, cov_ij],
            [cov_ij, uj * uj + (us * a_j) ** 2],
        ],
        dtype=np.float64,
    )
    grad = np.array([1.0 / a_j, -a_i / (a_j * a_j)], dtype=np.float64)
    var_ratio = max(0.0, float(grad @ sigma_a @ grad))
    u_ratio = float(math.sqrt(var_ratio))
    rel_unc = float(u_ratio / ratio) if ratio > 0.0 else 0.0

    rel_i_single = float(math.hypot(ui / a_i, us)) if a_i > 0.0 else us
    rel_j_single = float(math.hypot(uj / a_j, us))
    return RatioUncertaintyResult(
        ratio=ratio,
        u_ratio=u_ratio,
        rel_uncertainty=rel_unc,
        single_channel_i_rel_unc=rel_i_single,
        single_channel_j_rel_unc=rel_j_single,
    )


def apply_exposure_sinc_correction(
    amplitude: float,
    u_amplitude: float,
    frequency_hz: float,
    exposure_us: float,
) -> ExposureCorrectionResult:
    """Compensate exposure integration sinc(f * T_exp) strictly below the -3 dB cutoff."""
    amp = float(amplitude)
    u_amp = float(u_amplitude)
    freq = float(frequency_hz)
    exp_us = float(exposure_us)
    if not all(math.isfinite(v) for v in (amp, u_amp, freq, exp_us)):
        raise ValueError("Inputs to apply_exposure_sinc_correction must be finite")
    if amp < 0.0 or u_amp < 0.0 or freq < 0.0 or exp_us <= 0.0:
        raise ValueError("Invalid negative amplitude/frequency or non-positive exposure_us")

    t_exp_s = exp_us * 1e-6
    f_cutoff_hz = 0.443 / t_exp_s
    if freq > f_cutoff_hz:
        raise ValueError(
            f"Refusing exposure sinc inversion at {freq:.2f} Hz > -3 dB guard {f_cutoff_hz:.2f} Hz "
            f"(T_exp={exp_us:.1f} us)."
        )

    attenuation = float(np.sinc(freq * t_exp_s))
    scale = 1.0 / attenuation
    return ExposureCorrectionResult(
        corrected_amplitude=float(amp * scale),
        corrected_uncertainty=float(u_amp * scale),
        attenuation_factor=attenuation,
        correction_scale=scale,
        f_cutoff_hz=float(f_cutoff_hz),
    )


def propagate_velocity_uncertainty(
    disp_mm: float,
    freq_hz: float,
    u_disp_mm: float,
    u_freq_hz: float,
    *,
    snr_db: float | None = None,
    min_snr_db: float = 10.0,
) -> DerivedKinematicsResult:
    """Propagate displacement and frequency uncertainty into sinusoidal velocity V = 2*pi*f*D."""
    d = float(disp_mm)
    f = float(freq_hz)
    ud = float(u_disp_mm)
    uf = float(u_freq_hz)
    if not all(math.isfinite(v) for v in (d, f, ud, uf)) or d < 0.0 or f <= 0.0 or ud < 0.0 or uf < 0.0:
        raise ValueError("Invalid non-finite or out-of-range inputs for velocity propagation")

    vel = 2.0 * math.pi * f * d
    u_vel = float(math.hypot(2.0 * math.pi * f * ud, 2.0 * math.pi * d * uf))
    rel = float(u_vel / vel) if vel > 0.0 else 0.0
    low_snr = snr_db is not None and (not math.isfinite(snr_db) or float(snr_db) < float(min_snr_db))
    return DerivedKinematicsResult(
        quantity="velocity_mm_s",
        value=vel,
        u_value=u_vel,
        rel_uncertainty=rel,
        suppressed=False,
        reason="LOW_SNR_BELOW_10DB_WARNING" if low_snr else None,
    )


def propagate_acceleration_uncertainty(
    disp_mm: float,
    freq_hz: float,
    u_disp_mm: float,
    u_freq_hz: float,
    *,
    snr_db: float,
    min_snr_db: float = 10.0,
    in_g: bool = False,
) -> DerivedKinematicsResult:
    """Propagate uncertainty into narrowband acceleration (2*pi*f)^2 * D, gating low SNR < 10 dB."""
    d = float(disp_mm)
    f = float(freq_hz)
    ud = float(u_disp_mm)
    uf = float(u_freq_hz)
    if not all(math.isfinite(v) for v in (d, f, ud, uf)) or d < 0.0 or f <= 0.0 or ud < 0.0 or uf < 0.0:
        raise ValueError("Invalid non-finite or out-of-range inputs for acceleration propagation")

    qty: Literal["acceleration_mm_s2", "acceleration_g"] = (
        "acceleration_g" if in_g else "acceleration_mm_s2"
    )
    if not math.isfinite(snr_db) or float(snr_db) < float(min_snr_db):
        return DerivedKinematicsResult(
            quantity=qty,
            value=None,
            u_value=None,
            rel_uncertainty=None,
            suppressed=True,
            reason=f"SUPPRESSED_LOW_SNR_BELOW_{min_snr_db:.0f}DB",
        )

    omega = 2.0 * math.pi * f
    acc_mm_s2 = (omega * omega) * d
    u_acc_d = (omega * omega) * ud
    u_acc_f = 2.0 * ((2.0 * math.pi) ** 2) * f * d * uf
    u_acc_mm_s2 = float(math.hypot(u_acc_d, u_acc_f))
    divisor = STANDARD_GRAVITY_MM_S2 if in_g else 1.0
    acc_out = acc_mm_s2 / divisor
    u_out = u_acc_mm_s2 / divisor
    rel = float(u_out / acc_out) if acc_out > 0.0 else 0.0
    return DerivedKinematicsResult(
        quantity=qty,
        value=acc_out,
        u_value=u_out,
        rel_uncertainty=rel,
        suppressed=False,
        reason=None,
    )


def estimate_tracking_noise_floor_px(
    trace_px: np.ndarray,
    valid_mask: np.ndarray,
    fs_hz: float,
    texture_score: TextureScore | None = None,
    *,
    sigma_intensity: float = 1.5,
    nperseg: int | None = None,
) -> tuple[float, float]:
    """Estimate per-sensor pixel tracking uncertainty max(sigma_HF_PSD, sigma_CRLB)."""
    arr = np.asarray(trace_px, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if arr.ndim == 2 and arr.shape[1] == 2:
        finite = np.all(np.isfinite(arr), axis=1) & mask
    elif arr.ndim == 1:
        finite = np.isfinite(arr) & mask
        arr = arr[:, None]
    else:
        raise ValueError(f"trace_px must have shape (T,) or (T, 2), got {arr.shape}")

    sigma_crlb = 0.0
    if texture_score is not None and texture_score.dof_mode != "REJECTED":
        sssig_eff = (
            float(texture_score.lambda_1)
            if texture_score.dof_mode == "1D_DIRECTIONAL"
            else max(float(texture_score.lambda_2), 0.5 * float(texture_score.sssig))
        )
        if sssig_eff > 1e-6:
            sigma_crlb = float(sigma_intensity / math.sqrt(sssig_eff))

    n_samples = len(arr)
    n_valid = int(np.sum(finite))
    sigma_hf = 0.0
    dof_track = 30.0
    if n_valid >= 16 and n_samples >= 32 and math.isfinite(fs_hz) and fs_hz > 0.0:
        valid_idx = np.flatnonzero(finite)
        seg_len = int(min(max(16, n_samples // 4), 128)) if nperseg is None else min(n_samples, int(nperseg))
        seg_len = max(16, seg_len)
        nyq = 0.5 * float(fs_hz)
        hf_sigmas: list[float] = []
        for ax in range(arr.shape[1]):
            col = np.interp(np.arange(n_samples), valid_idx, arr[valid_idx, ax])
            col_d = signal.detrend(col, type="linear")
            freqs, psd = signal.welch(
                col_d,
                fs=float(fs_hz),
                window="hann",
                nperseg=seg_len,
                noverlap=seg_len // 2,
                detrend="constant",
                average="mean",
            )
            hf_band = (freqs >= 0.65 * nyq) & (freqs <= 0.95 * nyq)
            if not np.any(hf_band):
                hf_band = freqs >= 0.5 * nyq
            if np.any(hf_band):
                med_psd = float(np.median(psd[hf_band]))
                hf_sigmas.append(math.sqrt(max(0.0, med_psd * nyq)))
        if hf_sigmas:
            sigma_hf = float(np.mean(hf_sigmas))
            k_approx = max(2, 1 + (n_samples - seg_len) // max(1, seg_len // 2))
            dof_track = max(8.0, float(k_approx * 2))

    return float(max(sigma_hf, sigma_crlb)), float(dof_track)


def _append_unique(items: list[str], code: str) -> None:
    if code not in items:
        items.append(code)


def _infer_dominant_target_frequencies_hz(
    sensors: Sequence[VirtualSensorSpec],
    *,
    compensated_px: np.ndarray | None,
    disp_mm: np.ndarray | None,
    timeseries: VirtualSensorTimeSeries | None,
    fs_hz: float,
    f_min_hz: float,
    f_max_hz: float,
) -> list[float]:
    """Auto-infer dominant target frequencies via Welch PSD when caller omits target_frequencies_hz."""
    if not (math.isfinite(fs_hz) and fs_hz > 0.0):
        return []

    target_specs = [s for s in sensors if s.role == "TARGET"]
    if not target_specs:
        return []

    traces: list[tuple[np.ndarray, np.ndarray | None]] = []
    if compensated_px is not None:
        comp_arr = np.asarray(compensated_px, dtype=np.float64)
        for ti in range(min(len(target_specs), comp_arr.shape[0])):
            if target_specs[ti].dof_mode == "REJECTED":
                continue
            traces.append((comp_arr[ti], None))
    elif disp_mm is not None:
        mm_arr = np.asarray(disp_mm, dtype=np.float64)
        for ti in range(min(len(target_specs), mm_arr.shape[0])):
            if target_specs[ti].dof_mode == "REJECTED":
                continue
            traces.append((mm_arr[ti], None))
    elif timeseries is not None:
        ts_idx_by_id = {sid: idx for idx, sid in enumerate(timeseries.sensor_ids)}
        for sp in target_specs:
            if sp.dof_mode == "REJECTED" or sp.sensor_id not in ts_idx_by_id:
                continue
            ts_i = ts_idx_by_id[sp.sensor_id]
            traces.append((np.asarray(timeseries.raw_px[ts_i], dtype=np.float64), timeseries.valid_mask[ts_i]))

    inferred: list[float] = []
    upper = float(f_max_hz) if math.isfinite(f_max_hz) and f_max_hz > f_min_hz else 0.45 * float(fs_hz)
    lower = max(0.0, float(f_min_hz))
    for arr, extra_mask in traces:
        if arr.ndim != 2 or arr.shape[0] < 32:
            continue
        valid = np.all(np.isfinite(arr), axis=1)
        if extra_mask is not None and len(extra_mask) == arr.shape[0]:
            valid = valid & np.asarray(extra_mask, dtype=bool)
        if int(np.sum(valid)) < 16:
            continue
        valid_idx = np.flatnonzero(valid)
        n_samp = arr.shape[0]
        seg_len = max(16, int(min(256, max(32, n_samp // 4))))
        seg_len = min(seg_len, n_samp)
        if seg_len < 16:
            continue
        best_power = 0.0
        best_freq: float | None = None
        for ax in range(arr.shape[1]):
            col = np.interp(np.arange(n_samp), valid_idx, arr[valid_idx, ax])
            col_d = signal.detrend(col, type="linear")
            if float(np.std(col_d)) <= 1e-9:
                continue
            freqs, psd = signal.welch(
                col_d,
                fs=float(fs_hz),
                window="hann",
                nperseg=seg_len,
                noverlap=seg_len // 2,
                detrend="constant",
                average="mean",
            )
            band = (freqs > 0.0) & (freqs >= lower) & (freqs <= upper)
            if not np.any(band):
                band = freqs > 0.0
            idx_band = np.flatnonzero(band)
            if len(idx_band) == 0:
                continue
            pk = int(idx_band[np.argmax(psd[idx_band])])
            pw = float(psd[pk])
            if pw > 1e-18 and pw > best_power:
                best_power = pw
                best_freq = float(freqs[pk])
        if best_freq is not None and best_freq > 0.0:
            inferred.append(best_freq)
    return inferred


def evaluate_mesh_metrology(
    acquisition: AcquisitionMetadata,
    frequency_envelope: FrequencyEnvelope,
    sensors: Sequence[VirtualSensorSpec],
    *,
    timeseries: VirtualSensorTimeSeries | None = None,
    ego_motion: EgoMotionResult | None = None,
    calibration: CameraCalibration | None = None,
    compensated_px: np.ndarray | None = None,
    disp_mm: np.ndarray | None = None,
    target_frequencies_hz: Sequence[float] | None = None,
    texture_scores: Sequence[TextureScore] | None = None,
    calibration_landmarks_px: np.ndarray | None = None,
    n_segments_eff: float | None = None,
    min_valid_frame_fraction: float = 0.5,
    sigma_intensity: float = 1.5,
    contaminated_target_ids: Sequence[str] | None = None,
    has_uncontaminated_target_signal: bool | None = None,
    nominal_rpm: float | None = None,
    uncertainty_state: Literal[
        "EMPIRICALLY_VALIDATED",
        "MODEL_ESTIMATED_UNVALIDATED",
        "INSUFFICIENT_EVIDENCE",
    ] = "MODEL_ESTIMATED_UNVALIDATED",
) -> tuple[MeasurementValidity, dict[str, UncertaintyBudget], dict[str, float]]:
    """Evaluate metrology validity, allowed analyses, and per-sensor GUM UncertaintyBudget."""
    permitted: list[str] = [
        PIXEL_SPECTRUM,
        PHYSICAL_DISPLACEMENT,
        PHYSICAL_VELOCITY,
        CROSS_PHASE,
        ODS,
        OMA_FDD,
        ML_DIAGNOSTICS,
    ]
    reasons: list[str] = []
    degraded = False
    rejected = False

    def _strip(*names: str) -> None:
        for name in names:
            if name in permitted:
                permitted.remove(name)

    # 1. Geometric calibration hierarchy
    if calibration is None or calibration.level == "PIXEL_ONLY":
        cal_state: Literal["CALIBRATED_PLANAR", "CALIBRATED_SCALAR_LEGACY", "PIXEL_ONLY"] = "PIXEL_ONLY"
        # PIXEL_ONLY is an informational unit-scope notice rather than hardware instability:
        # strip physical mm outputs while letting healthy clean pixel measurements report VALID.
        _append_unique(reasons, REASON_PIXEL_ONLY_UNCALIBRATED)
        _strip(PHYSICAL_DISPLACEMENT, PHYSICAL_VELOCITY)
    elif calibration.level == "SCALAR_LEGACY":
        cal_state = "CALIBRATED_SCALAR_LEGACY"
        degraded = True
        _append_unique(reasons, REASON_UNQUANTIFIED_PERSPECTIVE)
        if calibration.physical_scale_rel_unc is None:
            _append_unique(reasons, REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED)
    else:
        cal_state = "CALIBRATED_PLANAR"
        if calibration.physical_scale_rel_unc is None:
            _append_unique(reasons, REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED)
        if calibration.reprojection_rmse_px is not None and calibration.reprojection_rmse_px > 1.5:
            rejected = True
            _append_unique(reasons, REASON_CALIBRATION_REPROJECTION_EXCEEDED)
            _strip(PHYSICAL_DISPLACEMENT, PHYSICAL_VELOCITY)

    # 2. Exposure attenuation gate
    if not frequency_envelope.exposure_attenuation_quantified:
        degraded = True
        _append_unique(reasons, REASON_EXPOSURE_UNQUANTIFIED)

    # 3. Timing jitter & dropped frames
    if acquisition.timestamp_jitter_ratio >= 0.15 or frequency_envelope.limiting_factor == "JITTER":
        rejected = True
        _append_unique(reasons, REASON_TIMESTAMP_JITTER_EXCESSIVE)
        _strip(
            PIXEL_SPECTRUM,
            PHYSICAL_DISPLACEMENT,
            PHYSICAL_VELOCITY,
            CROSS_PHASE,
            ODS,
            OMA_FDD,
            ML_DIAGNOSTICS,
        )
    elif acquisition.timestamp_jitter_ratio > 0.05:
        degraded = True
        _append_unique(reasons, REASON_TIMESTAMP_JITTER_EXCESSIVE)
        _strip(CROSS_PHASE, ODS)

    if acquisition.dropped_frame_fraction > 0.02:
        degraded = True
        if acquisition.dropped_frame_fraction > 0.25:
            rejected = True
        _append_unique(reasons, REASON_DROPPED_FRAMES_EXCESSIVE)
        _strip(CROSS_PHASE, ODS)

    # 4. Vertical span / Rolling-shutter phase gate
    y_centers = [s.ref_center_px[1] for s in sensors]
    span_y = float(max(y_centers) - min(y_centers)) if len(y_centers) >= 2 else 0.0

    inferred_freqs = [
        float(f)
        for f in (target_frequencies_hz or ())
        if f is not None and math.isfinite(float(f)) and float(f) > 0.0
    ]
    if not inferred_freqs:
        inferred_freqs = _infer_dominant_target_frequencies_hz(
            sensors,
            compensated_px=compensated_px,
            disp_mm=disp_mm,
            timeseries=timeseries,
            fs_hz=acquisition.measured_fps,
            f_min_hz=frequency_envelope.f_min_hz,
            f_max_hz=frequency_envelope.f_max_hz,
        )
    if acquisition.shutter_mode == "GLOBAL":
        if any(f > frequency_envelope.f_max_hz for f in inferred_freqs):
            degraded = True
            _append_unique(reasons, REASON_INSUFFICIENT_BANDWIDTH)
            _strip(CROSS_PHASE, ODS)
    elif span_y > 0.0:
        if frequency_envelope.phase_f_max_hz is None:
            degraded = True
            if (
                acquisition.timestamp_jitter_ratio <= 0.05
                and acquisition.dropped_frame_fraction <= 0.02
            ):
                _append_unique(reasons, REASON_ROLLING_SHUTTER_UNQUANTIFIED)
            _strip(CROSS_PHASE, ODS)
        else:
            phase_limit = float(frequency_envelope.phase_f_max_hz)
            freq_exceeds = any(f > phase_limit for f in inferred_freqs)
            envelope_phase_limited = (
                not inferred_freqs and phase_limit < frequency_envelope.f_max_hz
            )
            if phase_limit < frequency_envelope.f_min_hz or freq_exceeds or envelope_phase_limited:
                degraded = True
                if acquisition.shutter_mode == "ROLLING" or phase_limit < frequency_envelope.f_max_hz:
                    _append_unique(reasons, REASON_ROLLING_SHUTTER_PHASE_GATED)
                else:
                    _append_unique(reasons, REASON_INSUFFICIENT_BANDWIDTH)
                _strip(CROSS_PHASE, ODS)

    # 5. Ego-motion & parallax gating
    anchor_specs = [s for s in sensors if s.role == "STATIC_ANCHOR"]
    u_ego_px = 0.0
    u_parallax_px = 0.0
    if ego_motion is not None:
        if ego_motion.loao_rmse_px is not None and math.isfinite(ego_motion.loao_rmse_px):
            u_ego_px = float(ego_motion.loao_rmse_px)
        u_parallax_px = float(ego_motion.parallax_assessment.u_parallax_px)
        p_status = ego_motion.parallax_assessment.status
        if p_status == "REJECTED_PARALLAX":
            rejected = True
            _append_unique(reasons, REASON_PARALLAX_EXCEEDS_SNR)
            _strip(
                PHYSICAL_DISPLACEMENT,
                PHYSICAL_VELOCITY,
                CROSS_PHASE,
                ODS,
                OMA_FDD,
                ML_DIAGNOSTICS,
            )
        elif p_status == "DEGRADED_PARALLAX_UNVERIFIED":
            degraded = True
            _append_unique(reasons, REASON_DEGRADED_PARALLAX_UNVERIFIED)
            _strip(
                PHYSICAL_DISPLACEMENT,
                PHYSICAL_VELOCITY,
                CROSS_PHASE,
                ODS,
            )

        if ego_motion.contaminated_anchor_ids:
            degraded = True
            _append_unique(reasons, REASON_CONTAMINATED_ANCHOR)
        if ego_motion.tier_used == "NONE" and len(anchor_specs) > 0:
            degraded = True
            _append_unique(reasons, REASON_INSUFFICIENT_ANCHORS)
        if ego_motion.is_rotational_instability:
            degraded = True
            _append_unique(reasons, REASON_EXCESSIVE_CAMERA_ROLL)

    # 6. Bandwidth sanity gate & Nyquist aliasing guard against entered nominal RPM
    if frequency_envelope.f_max_hz <= frequency_envelope.f_min_hz:
        rejected = True
        _append_unique(reasons, REASON_INSUFFICIENT_BANDWIDTH)

    if nominal_rpm is not None and math.isfinite(float(nominal_rpm)) and float(nominal_rpm) > 0.0:
        f1_nom = float(nominal_rpm) / 60.0
        if f1_nom > float(frequency_envelope.f_max_hz):
            degraded = True
            _append_unique(reasons, REASON_FUNDAMENTAL_ABOVE_NYQUIST)
            _strip(CROSS_PHASE, ODS, ML_DIAGNOSTICS)

    # 7. Per-sensor health & UncertaintyBudget assembly
    target_specs = [s for s in sensors if s.role == "TARGET"]
    spec_idx_by_id = {s.sensor_id: idx for idx, s in enumerate(sensors)}
    ts_idx_by_id = (
        {sid: idx for idx, sid in enumerate(timeseries.sensor_ids)}
        if timeseries is not None
        else {}
    )
    scores_list = (
        list(texture_scores)
        if texture_scores is not None
        else (list(timeseries.texture_scores) if timeseries is not None else [])
    )

    valid_target_count = 0
    for s_spec in target_specs:
        m_idx = spec_idx_by_id[s_spec.sensor_id]
        t_score = scores_list[m_idx] if m_idx < len(scores_list) else None
        if s_spec.dof_mode == "REJECTED":
            degraded = True
            if t_score is not None and t_score.classification == TEXTURE_REJECTED_SATURATED:
                _append_unique(reasons, REASON_REJECTED_SATURATED)
            else:
                _append_unique(reasons, REASON_REJECTED_LOW_TEXTURE)
            continue
        if s_spec.dof_mode == "1D_DIRECTIONAL":
            _append_unique(reasons, REASON_UNOBSERVABLE_APERTURE)

        if timeseries is not None and s_spec.sensor_id in ts_idx_by_id:
            ts_i = ts_idx_by_id[s_spec.sensor_id]
            v_frac = float(np.mean(timeseries.valid_mask[ts_i])) if timeseries.valid_mask.shape[1] > 0 else 0.0
            if v_frac < float(min_valid_frame_fraction):
                degraded = True
                _append_unique(reasons, REASON_TRACKING_CORRELATION_LOW)
                continue
            if s_spec.dof_mode == "1D_DIRECTIONAL" and v_frac < 0.90:
                degraded = True
                _append_unique(reasons, REASON_TRACKING_CORRELATION_LOW)
        valid_target_count += 1

    if len(target_specs) == 0 or valid_target_count == 0:
        rejected = True
        _append_unique(reasons, REASON_NO_VALID_SENSORS)
        _strip(
            PHYSICAL_DISPLACEMENT,
            PHYSICAL_VELOCITY,
            CROSS_PHASE,
            ODS,
            OMA_FDD,
            ML_DIAGNOSTICS,
        )
    elif valid_target_count < 2:
        _strip(CROSS_PHASE, ODS, OMA_FDD)

    contam_target_set = {str(sid) for sid in (contaminated_target_ids or ())}
    if contam_target_set:
        degraded = True
        _append_unique(reasons, REASON_CONTAMINATED_ANCHOR)
        if ego_motion is not None and ego_motion.anchor_rms_px > 0.05:
            if ego_motion.is_rotational_instability:
                _append_unique(reasons, REASON_EXCESSIVE_CAMERA_ROLL)
                if ego_motion.anchor_translation_rms_px > max(
                    0.35, 0.55 * ego_motion.rotational_edge_disp_rms_px
                ):
                    _append_unique(reasons, REASON_EXCESSIVE_CAMERA_SHAKE)
            else:
                _append_unique(reasons, REASON_EXCESSIVE_CAMERA_SHAKE)
        all_valid_contaminated = valid_target_count > 0 and len(contam_target_set) >= valid_target_count
        no_clean_signal = has_uncontaminated_target_signal is False
        if all_valid_contaminated or no_clean_signal:
            rejected = True
            _strip(
                PHYSICAL_DISPLACEMENT,
                PHYSICAL_VELOCITY,
                CROSS_PHASE,
                ODS,
                OMA_FDD,
                ML_DIAGNOSTICS,
            )

    # Exposure sinc scale evaluated at max nominal observed frequency within -3 dB guard
    exp_sinc_scale = 1.0
    if acquisition.exposure_us is not None and inferred_freqs:
        t_exp_s = float(acquisition.exposure_us) * 1e-6
        f_lim = min(0.443 / t_exp_s, max(inferred_freqs))
        if f_lim > 0.0:
            att = float(np.sinc(f_lim * t_exp_s))
            if att > 1e-6:
                exp_sinc_scale = max(1.0, 1.0 / att)

    budgets: dict[str, UncertaintyBudget] = {}
    target_order_map = {s.sensor_id: ti for ti, s in enumerate(target_specs)}
    n_used_anchors = len(ego_motion.used_anchor_ids) if ego_motion is not None else 0
    dof_ego = (
        max(2.0, float(max(1, n_used_anchors - 1)) * float(n_segments_eff or 8.0))
        if u_ego_px > 0.0
        else 1e6
    )
    dof_type_b = 50.0  # JCGM Type B conservative finite-reliability bound

    for s_spec in target_specs:
        ti = target_order_map[s_spec.sensor_id]
        m_idx = spec_idx_by_id[s_spec.sensor_id]
        t_score = scores_list[m_idx] if m_idx < len(scores_list) else None

        if compensated_px is not None and ti < len(compensated_px):
            trace_px = compensated_px[ti]
            mask_t = (
                timeseries.valid_mask[ts_idx_by_id[s_spec.sensor_id]]
                if timeseries is not None and s_spec.sensor_id in ts_idx_by_id
                else np.all(np.isfinite(trace_px), axis=1)
            )
            u_track_px, dof_track = estimate_tracking_noise_floor_px(
                trace_px,
                mask_t,
                acquisition.measured_fps,
                texture_score=t_score,
                sigma_intensity=sigma_intensity,
            )
        elif timeseries is not None and s_spec.sensor_id in ts_idx_by_id:
            ts_i = ts_idx_by_id[s_spec.sensor_id]
            u_track_px, dof_track = estimate_tracking_noise_floor_px(
                timeseries.raw_px[ts_i],
                timeseries.valid_mask[ts_i],
                acquisition.measured_fps,
                texture_score=t_score,
                sigma_intensity=sigma_intensity,
            )
        else:
            u_track_px = 0.01
            dof_track = 30.0

        u_track_px *= exp_sinc_scale
        u_cal_rel = 0.0
        u_comb_mm: float | None = None
        u_exp_mm: float | None = None
        dof_eff = dof_track

        if calibration is not None and calibration.level in ("PLANAR_CALIBRATED", "SCALAR_LEGACY"):
            u_cal_rel = estimate_homography_scale_uncertainty(
                s_spec.ref_center_px, calibration, calibration_landmarks_px
            )
            j_geom = compute_local_jacobian(s_spec.ref_center_px, calibration)
            # Pixel-domain covariance components per axis
            var_track_px = u_track_px * u_track_px
            var_ego_px = u_ego_px * u_ego_px
            var_par_px = u_parallax_px * u_parallax_px
            sigma_x_tot = (var_track_px + var_ego_px + var_par_px) * np.eye(2, dtype=np.float64)
            sigma_y_tot = j_geom @ sigma_x_tot @ j_geom.T
            eig_max_mm2 = max(0.0, float(np.max(np.linalg.eigvalsh(sigma_y_tot))))

            # Representative RMS displacement in mm for multiplicative scale term
            disp_rms_mm = 0.0
            if disp_mm is not None and ti < len(disp_mm):
                vm_d = np.all(np.isfinite(disp_mm[ti]), axis=1)
                if np.any(vm_d):
                    centered_d = disp_mm[ti, vm_d] - np.mean(disp_mm[ti, vm_d], axis=0)
                    disp_rms_mm = float(np.sqrt(np.mean(np.sum(centered_d ** 2, axis=1))))

            u_scale_mm = u_cal_rel * disp_rms_mm
            u_comb_mm = float(math.sqrt(eig_max_mm2 + u_scale_mm * u_scale_mm))

            # Project individual pixel components via max singular value of J_geom for Welch-Satterthwaite
            j_op = float(np.linalg.norm(j_geom, ord=2))
            comp_dofs = [
                (j_op * u_track_px, dof_track),
                (j_op * u_ego_px, dof_ego),
                (j_op * u_parallax_px, dof_type_b),
                (u_scale_mm, dof_type_b),
            ]
            denom_ws = sum((u_c ** 4) / max(nu_c, 1.0) for u_c, nu_c in comp_dofs if u_c > 0.0)
            if denom_ws > 1e-24 and u_comb_mm > 0.0:
                dof_eff = float(np.clip((u_comb_mm ** 4) / denom_ws, 2.0, 1e6))
            else:
                dof_eff = max(2.0, min(dof_track, 1e6))

            k_factor = float(stats.t.ppf(0.975, df=dof_eff))
            u_exp_mm = float(k_factor * u_comb_mm)
        else:
            u_tot_px = math.sqrt(u_track_px ** 2 + u_ego_px ** 2 + u_parallax_px ** 2)
            comp_dofs_px = [
                (u_track_px, dof_track),
                (u_ego_px, dof_ego),
                (u_parallax_px, dof_type_b),
            ]
            denom_ws = sum((u_c ** 4) / max(nu_c, 1.0) for u_c, nu_c in comp_dofs_px if u_c > 0.0)
            if denom_ws > 1e-24 and u_tot_px > 0.0:
                dof_eff = float(np.clip((u_tot_px ** 4) / denom_ws, 2.0, 1e6))
            k_factor = float(stats.t.ppf(0.975, df=dof_eff))

        budgets[s_spec.sensor_id] = UncertaintyBudget(
            u_tracking_px=float(u_track_px),
            u_ego_residual_px=float(u_ego_px),
            u_parallax_px=float(u_parallax_px),
            u_calibration_rel=float(u_cal_rel),
            u_combined_disp_mm=u_comb_mm,
            u_expanded_95_disp_mm=u_exp_mm,
            k_factor=float(k_factor),
            dof_effective=float(dof_eff),
        )

    if rejected:
        validity_state: Literal["VALID", "DEGRADED", "REJECTED"] = "REJECTED"
        _strip(
            PHYSICAL_DISPLACEMENT,
            PHYSICAL_VELOCITY,
            CROSS_PHASE,
            ODS,
            OMA_FDD,
            ML_DIAGNOSTICS,
        )
    elif degraded:
        validity_state = "DEGRADED"
    else:
        validity_state = "VALID"

    validity = MeasurementValidity(
        calibration_state=cal_state,
        validity_state=validity_state,
        uncertainty_state=uncertainty_state,
        frequency_envelope=frequency_envelope,
        permitted_analyses=permitted,
        reasons=reasons,
    )

    budget_vals = list(budgets.values())
    summary_metrics: dict[str, float] = {
        "u_ego_residual_px": float(u_ego_px),
        "u_parallax_px": float(u_parallax_px),
        "u_tracking_px_mean": (
            float(np.mean([b.u_tracking_px for b in budget_vals])) if budget_vals else 0.0
        ),
        "u_calibration_rel_max": (
            float(max(b.u_calibration_rel for b in budget_vals)) if budget_vals else 0.0
        ),
        "exposure_sinc_scale": float(exp_sinc_scale),
        "dof_effective_min": (
            float(min(b.dof_effective for b in budget_vals)) if budget_vals else 30.0
        ),
        "k_factor_max": float(max(b.k_factor for b in budget_vals)) if budget_vals else 2.0,
        "f_min_hz": float(frequency_envelope.f_min_hz),
        "f_max_hz": float(frequency_envelope.f_max_hz),
        "valid_target_count": float(valid_target_count),
    }
    comb_mms = [b.u_combined_disp_mm for b in budget_vals if b.u_combined_disp_mm is not None]
    exp_mms = [b.u_expanded_95_disp_mm for b in budget_vals if b.u_expanded_95_disp_mm is not None]
    if comb_mms and exp_mms:
        summary_metrics["u_combined_disp_mm_max"] = float(max(comb_mms))
        summary_metrics["u_expanded_95_disp_mm_max"] = float(max(exp_mms))

    return validity, budgets, summary_metrics
