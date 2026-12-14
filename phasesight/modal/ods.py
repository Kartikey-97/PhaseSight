"""Operational Deflection Shape (ODS) extraction and Modal Assurance Criterion (MAC)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from phasesight.metrology.validity import CROSS_PHASE, MeasurementValidity
from phasesight.modal.csd import CrossSpectralResult
from phasesight.virtual_sensors.models import OdsResult


def ods_to_complex_vector(
    ods: OdsResult,
    *,
    mask_invalid: bool = True,
    sensor_order: Sequence[str] | None = None,
) -> np.ndarray:
    """Convert an OdsResult into a 1D complex phasor vector A_i * exp(j * phi_i)."""
    idx_by_id = {sid: i for i, sid in enumerate(ods.sensor_ids)}
    ids = list(sensor_order) if sensor_order is not None else list(ods.sensor_ids)
    vec = np.zeros(len(ids), dtype=np.complex128)
    for k, sid in enumerate(ids):
        if sid not in idx_by_id:
            continue
        i = idx_by_id[sid]
        if mask_invalid and not ods.valid_mask[i]:
            continue
        amp = float(ods.amplitudes[i])
        rad = math.radians(float(ods.phases_deg[i]))
        vec[k] = amp * (math.cos(rad) + 1j * math.sin(rad))
    return vec


def compute_mac(
    psi_a: np.ndarray | Sequence[complex] | OdsResult,
    psi_b: np.ndarray | Sequence[complex] | OdsResult,
) -> float:
    """Compute Modal Assurance Criterion MAC(psi_a, psi_b) in [0.0, 1.0]."""
    if isinstance(psi_a, OdsResult) and isinstance(psi_b, OdsResult):
        common_ids = [sid for sid in psi_a.sensor_ids if sid in psi_b.sensor_ids]
        if not common_ids:
            return 0.0
        idx_a = {sid: i for i, sid in enumerate(psi_a.sensor_ids)}
        idx_b = {sid: i for i, sid in enumerate(psi_b.sensor_ids)}
        shared_ids = [
            sid
            for sid in common_ids
            if psi_a.valid_mask[idx_a[sid]] and psi_b.valid_mask[idx_b[sid]]
        ]
        if len(shared_ids) < 2:
            return 0.0
        vec_a = ods_to_complex_vector(psi_a, mask_invalid=True, sensor_order=shared_ids)
        vec_b = ods_to_complex_vector(psi_b, mask_invalid=True, sensor_order=shared_ids)
    else:
        vec_a = (
            ods_to_complex_vector(psi_a)
            if isinstance(psi_a, OdsResult)
            else np.asarray(psi_a, dtype=np.complex128).reshape(-1)
        )
        vec_b = (
            ods_to_complex_vector(psi_b)
            if isinstance(psi_b, OdsResult)
            else np.asarray(psi_b, dtype=np.complex128).reshape(-1)
        )

    if vec_a.shape != vec_b.shape or vec_a.size == 0:
        raise ValueError(f"Mode shape vectors must match non-empty shape, got {vec_a.shape} vs {vec_b.shape}")

    norm_a2 = float(np.vdot(vec_a, vec_a).real)
    norm_b2 = float(np.vdot(vec_b, vec_b).real)
    if norm_a2 <= 1e-24 or norm_b2 <= 1e-24:
        return 0.0
    cross = np.vdot(vec_a, vec_b)
    mac = float((abs(cross) ** 2) / (norm_a2 * norm_b2))
    return float(min(1.0, max(0.0, mac)))


def _select_highest_snr_reference(csd: CrossSpectralResult, bin_idx: int) -> int:
    best_idx = 0
    best_score = (-1.0, -1.0)
    for m, is_ok in enumerate(csd.channel_valid):
        if not is_ok:
            continue
        p_bin = float(csd.psd_matrix[bin_idx, m])
        if p_bin <= 1e-30:
            continue
        # Local SNR vs channel median PSD across non-DC bins (falls back to raw power)
        non_dc = csd.psd_matrix[1:, m] if len(csd.freqs_hz) > 1 else csd.psd_matrix[:, m]
        med = float(np.median(non_dc)) if non_dc.size > 0 else 0.0
        snr = p_bin / max(med, 1e-30)
        cand = (snr, p_bin)
        if cand > best_score:
            best_score = cand
            best_idx = m
    return best_idx


def extract_ods(
    csd: CrossSpectralResult,
    frequency_hz: float,
    validity: MeasurementValidity | None = None,
    reference_sensor_id: str | None = None,
    order_multiple: float | None = None,
    min_coherence: float = 0.70,
    baseline_ods: OdsResult | None = None,
) -> OdsResult:
    """Extract complex Operational Deflection Shape at nearest bin to frequency_hz."""
    req_freq = float(frequency_hz)
    if not math.isfinite(req_freq) or req_freq <= 0.0:
        raise ValueError(f"frequency_hz must be finite and > 0, got {frequency_hz}")

    if len(csd.freqs_hz) < 2:
        raise ValueError("CSD result must contain at least 2 frequency bins")

    # Exclude DC bin 0 so OdsResult.frequency_hz is strictly > 0
    bin_idx = 1 + int(np.argmin(np.abs(csd.freqs_hz[1:] - req_freq)))
    bin_freq_hz = float(csd.freqs_hz[bin_idx])
    reported_freq_hz = bin_freq_hz
    sum_psd = np.sum(csd.psd_matrix, axis=1)
    if 0 < bin_idx < len(csd.freqs_hz) - 1:
        y0, y1, y2 = np.log(np.maximum(sum_psd[bin_idx - 1 : bin_idx + 2], np.finfo(float).tiny))
        if y1 >= y0 and y1 >= y2:
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                offset = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
                reported_freq_hz = float(bin_freq_hz + offset * csd.df_hz)
        elif abs(req_freq - bin_freq_hz) <= 0.6 * csd.df_hz:
            reported_freq_hz = float(req_freq)
    if abs(req_freq - bin_freq_hz) <= 0.6 * csd.df_hz and abs(req_freq - reported_freq_hz) <= 0.6 * csd.df_hz:
        # Preserve higher-resolution Welch parabolic peak frequency when passed cleanly into extract_ods
        reported_freq_hz = float(req_freq)

    if reference_sensor_id is not None:
        if reference_sensor_id not in csd.sensor_ids:
            raise ValueError(
                f"reference_sensor_id '{reference_sensor_id}' not found in csd.sensor_ids"
            )
        ref_idx = csd.sensor_ids.index(reference_sensor_id)
    else:
        ref_idx = _select_highest_snr_reference(csd, bin_idx)
        reference_sensor_id = csd.sensor_ids[ref_idx]

    phase_blocked = False
    if validity is not None:
        phase_max = validity.frequency_envelope.phase_f_max_hz
        if CROSS_PHASE not in validity.permitted_analyses:
            phase_blocked = True
        elif phase_max is None or req_freq > float(phase_max) or bin_freq_hz > float(phase_max):
            phase_blocked = True

    ref_active = bool(csd.channel_valid[ref_idx] and csd.psd_matrix[bin_idx, ref_idx] > 1e-30)
    enough_dof = csd.n_segments_eff >= 4.0

    amplitudes: list[float] = []
    phases_deg: list[float] = []
    phase_unc_deg: list[float | None] = []
    coherences: list[float] = []
    valid_mask: list[bool] = []

    for i in range(len(csd.sensor_ids)):
        ch_active = bool(csd.channel_valid[i] and csd.psd_matrix[bin_idx, i] > 1e-30)
        amp_i = (
            float(math.sqrt(max(0.0, float(csd.psd_matrix[bin_idx, i])) * csd.enbw_hz))
            if ch_active
            else 0.0
        )
        coh_i = (
            float(np.clip(csd.coherence_matrix[bin_idx, i, ref_idx], 0.0, 1.0))
            if (ch_active and ref_active)
            else 0.0
        )

        if i == ref_idx:
            is_valid = bool(ref_active and enough_dof)
            # Keep OdsResult JSON-finite (0.0 deg wrt itself); phase_unc is 0.0 only when valid
            amplitudes.append(amp_i)
            phases_deg.append(0.0)
            phase_unc_deg.append(0.0 if is_valid else None)
            coherences.append(1.0 if ref_active else 0.0)
            valid_mask.append(is_valid)
            continue

        raw_phase = float(csd.phase_deg_matrix[bin_idx, i, ref_idx])
        raw_unc = float(csd.phase_unc_deg_matrix[bin_idx, i, ref_idx])
        is_valid = bool(
            not phase_blocked
            and ch_active
            and ref_active
            and enough_dof
            and coh_i >= float(min_coherence)
            and math.isfinite(raw_phase)
        )
        amplitudes.append(amp_i)
        coherences.append(coh_i)
        if is_valid:
            phases_deg.append(raw_phase)
            phase_unc_deg.append(raw_unc if math.isfinite(raw_unc) else None)
            valid_mask.append(True)
        else:
            # Store 0.0 (never leak uncompensated/incoherent raw angle) and mark valid_mask=False
            phases_deg.append(0.0)
            phase_unc_deg.append(None)
            valid_mask.append(False)

    current_ods = OdsResult(
        frequency_hz=reported_freq_hz,
        order_multiple=order_multiple,
        reference_sensor_id=reference_sensor_id,
        sensor_ids=list(csd.sensor_ids),
        amplitudes=amplitudes,
        phases_deg=phases_deg,
        phase_unc_deg=phase_unc_deg,
        coherences=coherences,
        valid_mask=valid_mask,
    )

    if baseline_ods is not None:
        common_ids = [sid for sid in current_ods.sensor_ids if sid in baseline_ods.sensor_ids]
        idx_cur = {sid: idx for idx, sid in enumerate(current_ods.sensor_ids)}
        idx_base = {sid: idx for idx, sid in enumerate(baseline_ods.sensor_ids)}
        both_valid_ids = [
            sid
            for sid in common_ids
            if current_ods.valid_mask[idx_cur[sid]] and baseline_ods.valid_mask[idx_base[sid]]
        ]
        baseline_mac: float | None = None
        amp_ratio: float | None = None
        if len(both_valid_ids) >= 2:
            baseline_mac = compute_mac(current_ods, baseline_ods)
        if both_valid_ids:
            v_cur = ods_to_complex_vector(current_ods, mask_invalid=True, sensor_order=both_valid_ids)
            v_base = ods_to_complex_vector(baseline_ods, mask_invalid=True, sensor_order=both_valid_ids)
            norm_base = float(np.linalg.norm(v_base))
            if norm_base > 1e-18:
                amp_ratio = float(np.linalg.norm(v_cur) / norm_base)
        current_ods = OdsResult(
            frequency_hz=current_ods.frequency_hz,
            order_multiple=current_ods.order_multiple,
            reference_sensor_id=current_ods.reference_sensor_id,
            sensor_ids=current_ods.sensor_ids,
            amplitudes=current_ods.amplitudes,
            phases_deg=current_ods.phases_deg,
            phase_unc_deg=current_ods.phase_unc_deg,
            coherences=current_ods.coherences,
            valid_mask=current_ods.valid_mask,
            baseline_mac=baseline_mac,
            amplitude_ratio_vs_baseline=amp_ratio,
        )

    return current_ods
