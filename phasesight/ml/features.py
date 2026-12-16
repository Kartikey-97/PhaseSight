"""Shared ML observability gates, order-band integration, and baseline-relative features.

This module is the single source of truth shared between offline Colab training
and PhaseSight runtime inference. It depends strictly on the Python standard
library, NumPy, and SciPy (no web, GUI, CV, or heavy ML framework imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np


TIER_2X = "TIER_2X"
TIER_3X = "TIER_3X"
TIER_4X = "TIER_4X"

ObservabilityTier = Literal["TIER_2X", "TIER_3X", "TIER_4X"]
OBSERVABILITY_TIERS: tuple[str, ...] = (TIER_2X, TIER_3X, TIER_4X)

TIER_THRESHOLDS: tuple[tuple[str, float], ...] = (
    (TIER_4X, 4.3),
    (TIER_3X, 3.3),
    (TIER_2X, 2.3),
)

ALL_MECHANISMS: tuple[str, ...] = ("unbalance", "misalignment", "looseness")

TIER_MECHANISMS: dict[str, list[str]] = {
    TIER_2X: ["unbalance", "misalignment"],
    TIER_3X: ["unbalance", "misalignment", "looseness"],
    TIER_4X: ["unbalance", "misalignment", "looseness"],
}

ORDER_DEFINITIONS: tuple[tuple[str, float], ...] = (
    ("0.5x", 0.5),
    ("1x", 1.0),
    ("1.5x", 1.5),
    ("2x", 2.0),
    ("2.5x", 2.5),
    ("3x", 3.0),
    ("4x", 4.0),
)

FEATURE_NAMES_BY_TIER: dict[str, tuple[str, ...]] = {
    TIER_2X: (
        "delta_1x_db",
        "delta_2x_db",
        "delta_2x_minus_1x_db",
        "delta_sub_db",
        "delta_half_orders_db",
        "delta_broadband_db",
    ),
    TIER_3X: (
        "delta_1x_db",
        "delta_2x_db",
        "delta_2x_minus_1x_db",
        "delta_sub_db",
        "delta_half_orders_db",
        "delta_broadband_db",
        "delta_3x_db",
        "delta_3x_minus_1x_db",
        "elevated_harmonic_count",
    ),
    TIER_4X: (
        "delta_1x_db",
        "delta_2x_db",
        "delta_2x_minus_1x_db",
        "delta_sub_db",
        "delta_half_orders_db",
        "delta_broadband_db",
        "delta_3x_db",
        "delta_3x_minus_1x_db",
        "elevated_harmonic_count",
        "delta_4x_db",
    ),
}

STANDALONE_FEATURE_NAMES_BY_TIER: dict[str, tuple[str, ...]] = {
    TIER_2X: (
        "ratio_2x_1x_db",
        "ratio_sub_1x_db",
        "ratio_half_1x_db",
        "prominence_1x_db",
        "spectral_entropy",
    ),
    TIER_3X: (
        "ratio_2x_1x_db",
        "ratio_sub_1x_db",
        "ratio_half_1x_db",
        "prominence_1x_db",
        "spectral_entropy",
        "ratio_3x_1x_db",
    ),
    TIER_4X: (
        "ratio_2x_1x_db",
        "ratio_sub_1x_db",
        "ratio_half_1x_db",
        "prominence_1x_db",
        "spectral_entropy",
        "ratio_3x_1x_db",
        "ratio_4x_1x_db",
    ),
}

_MIN_PSD_FLOOR = 1e-30


@dataclass(frozen=True)
class ObservabilityDecision:
    eligible: bool
    tier: str | None
    reason: str
    supported_mechanisms: list[str]
    f1_hz: float | None
    f_usable_hz: float


@dataclass(frozen=True)
class OrderBandSummary:
    nominal_f1_hz: float
    f1_refined_hz: float
    noise_floor_psd: float
    band_energies: dict[str, float]
    band_bin_counts: dict[str, int]
    prominence_1x_db: float
    prominence_2x_db: float | None
    broadband_energy: float
    tier: str | None
    df_hz: float
    f_usable_hz: float
    f_min_hz: float
    broadband_bin_count: int
    spectral_entropy: float


def tier_for_frequency_budget(
    nominal_rpm: float | None,
    f_usable_hz: float | None,
) -> str | None:
    """Determine observability tier from shaft speed (RPM) and usable frequency ceiling."""
    if (
        nominal_rpm is None
        or f_usable_hz is None
        or not math.isfinite(float(nominal_rpm))
        or not math.isfinite(float(f_usable_hz))
        or float(nominal_rpm) <= 0.0
        or float(f_usable_hz) <= 0.0
    ):
        return None
    f1_hz = float(nominal_rpm) / 60.0
    f_usable = float(f_usable_hz)
    for tier_name, multiplier in TIER_THRESHOLDS:
        if f_usable >= multiplier * f1_hz:
            return tier_name
    return None


def supported_mechanisms_for_tier(tier: str) -> list[str]:
    """Return ordered fault mechanisms supported in the requested observability tier."""
    if tier not in TIER_MECHANISMS:
        raise ValueError(f"Unsupported tier '{tier}'. Expected one of {OBSERVABILITY_TIERS}.")
    return list(TIER_MECHANISMS[tier])


def check_ml_observability(
    *,
    signal_quality: str | None,
    anchor_contaminated: bool = False,
    nominal_rpm: float | None,
    f_usable_hz: float | None,
    prominence_1x_db: float | None = None,
    min_prominence_1x_db: float = 6.0,
) -> ObservabilityDecision:
    """Enforce hard physics observability pre-gates before ML fault ranking."""
    usable_val = (
        float(f_usable_hz)
        if f_usable_hz is not None and math.isfinite(float(f_usable_hz))
        else 0.0
    )

    if nominal_rpm is None or not math.isfinite(float(nominal_rpm)) or float(nominal_rpm) <= 0.0:
        return ObservabilityDecision(
            eligible=False,
            tier=None,
            reason="Nominal shaft speed (RPM) must be specified and > 0 for order observability.",
            supported_mechanisms=[],
            f1_hz=None,
            f_usable_hz=usable_val,
        )

    f1_hz = float(nominal_rpm) / 60.0

    if f_usable_hz is None or not math.isfinite(float(f_usable_hz)) or usable_val <= 0.0:
        return ObservabilityDecision(
            eligible=False,
            tier=None,
            reason="Usable frequency ceiling f_usable_hz must be finite and > 0 Hz.",
            supported_mechanisms=[],
            f1_hz=f1_hz,
            f_usable_hz=usable_val,
        )

    if anchor_contaminated or signal_quality == "CONTAMINATED":
        return ObservabilityDecision(
            eligible=False,
            tier=None,
            reason="Rejected: anchor contamination flagged on vibration axis.",
            supported_mechanisms=[],
            f1_hz=f1_hz,
            f_usable_hz=usable_val,
        )

    if signal_quality != "VALID":
        return ObservabilityDecision(
            eligible=False,
            tier=None,
            reason=f"Rejected: signal quality is '{signal_quality}', expected 'VALID'.",
            supported_mechanisms=[],
            f1_hz=f1_hz,
            f_usable_hz=usable_val,
        )

    tier = tier_for_frequency_budget(nominal_rpm, usable_val)
    if tier is None:
        return ObservabilityDecision(
            eligible=False,
            tier=None,
            reason=(
                f"Rejected: usable bandwidth {usable_val:.2f} Hz < 2.3 * f1 "
                f"({2.3 * f1_hz:.2f} Hz at {float(nominal_rpm):.0f} RPM); 2X harmonic is unobservable."
            ),
            supported_mechanisms=[],
            f1_hz=f1_hz,
            f_usable_hz=usable_val,
        )

    if prominence_1x_db is not None and (
        not math.isfinite(float(prominence_1x_db))
        or float(prominence_1x_db) < float(min_prominence_1x_db)
    ):
        return ObservabilityDecision(
            eligible=False,
            tier=None,
            reason=(
                f"Rejected: 1X prominence {float(prominence_1x_db):.2f} dB < "
                f"{float(min_prominence_1x_db):.1f} dB threshold (prevents noise/noise ratios)."
            ),
            supported_mechanisms=[],
            f1_hz=f1_hz,
            f_usable_hz=usable_val,
        )

    mechanisms = supported_mechanisms_for_tier(tier)
    return ObservabilityDecision(
        eligible=True,
        tier=tier,
        reason=f"Eligible under {tier} ({', '.join(mechanisms)} observable up to {usable_val:.2f} Hz).",
        supported_mechanisms=mechanisms,
        f1_hz=f1_hz,
        f_usable_hz=usable_val,
    )


def displacement_psd_to_velocity_psd(
    freqs: np.ndarray, psd_disp: np.ndarray
) -> np.ndarray:
    """Convert displacement PSD P_xx(f) to velocity PSD P_vv(f) = (2*pi*f)^2 * P_xx(f)."""
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd_disp, dtype=np.float64)
    return ((2.0 * math.pi * f) ** 2) * p


def acceleration_psd_to_velocity_psd(
    freqs: np.ndarray, psd_acc: np.ndarray
) -> np.ndarray:
    """Convert acceleration PSD P_aa(f) to velocity PSD P_vv(f) = P_aa(f) / (2*pi*f)^2."""
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd_acc, dtype=np.float64)
    out = np.zeros_like(p, dtype=np.float64)
    pos = f > 0.0
    out[pos] = p[pos] / ((2.0 * math.pi * f[pos]) ** 2)
    return out


def extract_order_band_summary(
    freqs: np.ndarray,
    psd: np.ndarray,
    nominal_rpm: float,
    f_usable_hz: float,
    f_min_hz: float = 2.0,
) -> OrderBandSummary:
    """Refine 1X shaft frequency and integrate noise-floor-normalized order bands."""
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd, dtype=np.float64)
    if f.ndim != 1 or p.ndim != 1 or len(f) != len(p) or len(f) < 4:
        raise ValueError("freqs and psd must be 1D arrays of equal length >= 4.")
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(p)):
        raise ValueError("freqs and psd must contain only finite values.")
    diffs = np.diff(f)
    if np.any(diffs <= 0.0):
        raise ValueError("freqs must be strictly increasing.")
    if not math.isfinite(float(nominal_rpm)) or float(nominal_rpm) <= 0.0:
        raise ValueError("nominal_rpm must be finite and > 0.")
    if not math.isfinite(float(f_usable_hz)) or float(f_usable_hz) <= float(f_min_hz):
        raise ValueError("f_usable_hz must exceed f_min_hz.")

    p = np.maximum(p, 0.0)
    df = float(np.median(diffs))
    nominal_f1 = float(nominal_rpm) / 60.0
    eff_f_min = float(f_min_hz)
    eff_f_usable = float(f_usable_hz)

    in_usable = (f >= eff_f_min) & (f <= eff_f_usable)
    if not np.any(in_usable):
        raise ValueError(
            f"No frequency bins fall within [{eff_f_min:.2f}, {eff_f_usable:.2f}] Hz."
        )

    # Local 1X peak search within +/-5% of nominal_f1 (widened only if df > 5% nominal_f1)
    search_tol = 0.05 * nominal_f1
    mask_1x = (f >= max(eff_f_min, nominal_f1 - search_tol)) & (
        f <= min(eff_f_usable, nominal_f1 + search_tol)
    )
    if not np.any(mask_1x):
        widened_tol = max(search_tol, 1.15 * df)
        mask_1x = (f >= max(eff_f_min, nominal_f1 - widened_tol)) & (
            f <= min(eff_f_usable, nominal_f1 + widened_tol)
        )

    f1_refined = nominal_f1
    cand_indices = np.flatnonzero(mask_1x)
    if len(cand_indices) > 0:
        peak_idx = int(cand_indices[np.argmax(p[cand_indices])])
        rough_bw = max(0.08 * nominal_f1, 1.5 * df)
        rough_1x_mask = (f >= nominal_f1 - rough_bw) & (f <= nominal_f1 + rough_bw)
        bg_for_1x_mask = in_usable & (~rough_1x_mask)
        bg_1x = (
            float(np.median(p[bg_for_1x_mask]))
            if np.any(bg_for_1x_mask)
            else float(np.median(p[in_usable]))
        )
        prom_1x_candidate_db = 10.0 * math.log10(
            max(float(p[peak_idx]), _MIN_PSD_FLOOR) / max(bg_1x, _MIN_PSD_FLOOR)
        )
        if prom_1x_candidate_db >= 3.0:
            f_est = float(f[peak_idx])
            # Only apply parabolic sub-bin refinement when FFT grid is coarser than 5% of nominal_f1
            # so fine-grid transfer-function invariance (|H(f)|^2 = (2*pi*f)^4) stays exact.
            if (
                df > 0.05 * nominal_f1
                and 0 < peak_idx < len(f) - 1
                and p[peak_idx] >= p[peak_idx - 1]
                and p[peak_idx] >= p[peak_idx + 1]
            ):
                y0 = math.log(max(float(p[peak_idx - 1]), _MIN_PSD_FLOOR))
                y1 = math.log(max(float(p[peak_idx]), _MIN_PSD_FLOOR))
                y2 = math.log(max(float(p[peak_idx + 1]), _MIN_PSD_FLOOR))
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    offset = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
                    f_interp = f_est + offset * float(f[peak_idx + 1] - f[peak_idx])
                    if eff_f_min <= f_interp <= eff_f_usable:
                        f_est = f_interp
            f1_refined = f_est

    bw = max(0.08 * f1_refined, 1.5 * df)
    band_energies: dict[str, float] = {}
    band_bin_counts: dict[str, int] = {}
    order_masks: dict[str, np.ndarray] = {}
    in_any_order = np.zeros_like(f, dtype=bool)

    # Sub-synchronous region [max(f_min_hz, 0.30*f1), 0.80*f1]
    sub_mask = np.zeros_like(f, dtype=bool)
    sub_lo = max(eff_f_min, 0.30 * f1_refined)
    sub_hi = 0.80 * f1_refined
    if sub_lo < sub_hi <= eff_f_usable + 1e-9:
        sub_mask = (f >= sub_lo) & (f <= sub_hi)
        n_sub = int(np.sum(sub_mask))
        band_bin_counts["sub"] = n_sub
        band_energies["sub"] = float(np.sum(p[sub_mask]) * df) if n_sub > 0 else 0.0
        order_masks["sub"] = sub_mask

    # Synchronous & half-order windows
    for label, mult in ORDER_DEFINITIONS:
        fk = mult * f1_refined
        hi = fk + bw
        if hi <= eff_f_usable + 1e-9:
            lo = max(eff_f_min, fk - bw)
            if lo <= hi:
                mk = (f >= lo) & (f <= hi)
                in_any_order |= mk
                n_bins = int(np.sum(mk))
                band_bin_counts[label] = n_bins
                band_energies[label] = float(np.sum(p[mk]) * df) if n_bins > 0 else 0.0
                order_masks[label] = mk

    # Median PSD outside synchronous/half-order windows over [f_min_hz, f_usable_hz]
    bg_mask = in_usable & (~in_any_order)
    if np.any(bg_mask):
        noise_floor = float(np.median(p[bg_mask]))
        bb_non_sub = bg_mask & (~sub_mask)
        bb_mask = bb_non_sub if np.any(bb_non_sub) else bg_mask
    else:
        noise_floor = float(np.median(p[in_usable]))
        bb_mask = in_usable

    n_bb = int(np.sum(bb_mask))
    broadband_energy = float(np.sum(p[bb_mask]) * df) if n_bb > 0 else 0.0

    # Prominences vs background noise floor (using positive clamp only for log safety)
    def _band_prominence_db(label: str) -> float | None:
        mk = order_masks.get(label)
        if mk is None or not np.any(mk):
            return None
        peak_p = float(np.max(p[mk]))
        if noise_floor <= 0.0 and peak_p <= 0.0:
            return 0.0
        return float(
            10.0 * math.log10(max(peak_p, _MIN_PSD_FLOOR) / max(noise_floor, _MIN_PSD_FLOOR))
        )

    prom_1x = _band_prominence_db("1x")
    if prom_1x is None:
        prom_1x = 0.0
    prom_2x = _band_prominence_db("2x")

    # Normalized spectral entropy over [f_min_hz, f_usable_hz]
    p_usable = p[in_usable]
    p_sum = float(np.sum(p_usable))
    if p_sum > 0.0 and len(p_usable) > 1:
        prob = p_usable / p_sum
        pos_prob = prob[prob > 0.0]
        entropy = float(-np.sum(pos_prob * np.log(pos_prob)) / math.log(len(p_usable)))
    else:
        entropy = 1.0

    tier = tier_for_frequency_budget(nominal_rpm, eff_f_usable)

    return OrderBandSummary(
        nominal_f1_hz=nominal_f1,
        f1_refined_hz=f1_refined,
        noise_floor_psd=noise_floor,
        band_energies=band_energies,
        band_bin_counts=band_bin_counts,
        prominence_1x_db=float(prom_1x),
        prominence_2x_db=prom_2x,
        broadband_energy=broadband_energy,
        tier=tier,
        df_hz=df,
        f_usable_hz=eff_f_usable,
        f_min_hz=eff_f_min,
        broadband_bin_count=n_bb,
        spectral_entropy=entropy,
    )


def compute_noise_clamped_delta_db(
    e_now: float,
    e_base: float,
    bin_count: int,
    df_hz: float,
    noise_floor_base_psd: float,
    *,
    bin_count_base: int | None = None,
    df_hz_base: float | None = None,
) -> float:
    """Dimensionless noise-floor-clamped delta (dB) between current and baseline bands."""
    if bin_count <= 0:
        return 0.0
    bw_now = max(float(bin_count) * float(df_hz), 0.0)
    b_bins = bin_count if bin_count_base is None else bin_count_base
    b_df = df_hz if df_hz_base is None else df_hz_base
    bw_base = max(float(max(b_bins, 1)) * float(b_df), 0.0)

    n_base = max(float(noise_floor_base_psd), _MIN_PSD_FLOOR)
    floor_now = max(bw_now * n_base, _MIN_PSD_FLOOR)
    floor_base = max(bw_base * n_base, _MIN_PSD_FLOOR)

    snr_now = max(float(e_now) / floor_now, 1.0)
    snr_base = max(float(e_base) / floor_base, 1.0)
    return float(10.0 * math.log10(snr_now / snr_base))


def _single_axis_relative_features(
    current: OrderBandSummary,
    baseline: OrderBandSummary,
    tier: str,
) -> dict[str, float]:
    """Compute baseline-relative feature dict for one axis in the requested tier."""
    if tier not in FEATURE_NAMES_BY_TIER:
        raise ValueError(f"Unsupported tier '{tier}'. Expected one of {OBSERVABILITY_TIERS}.")

    n_base = baseline.noise_floor_psd

    def _band_delta(label: str) -> float:
        e_now = current.band_energies.get(label, 0.0)
        e_base = baseline.band_energies.get(label, 0.0)
        m_now = current.band_bin_counts.get(label, 0)
        m_base = baseline.band_bin_counts.get(label, m_now)
        return compute_noise_clamped_delta_db(
            e_now,
            e_base,
            m_now,
            current.df_hz,
            n_base,
            bin_count_base=m_base,
            df_hz_base=baseline.df_hz,
        )

    delta_1x = _band_delta("1x")
    delta_2x = _band_delta("2x")
    delta_sub = _band_delta("sub")

    # 0.5X + 1.5X aggregate half-order band
    e_half_now = current.band_energies.get("0.5x", 0.0) + current.band_energies.get("1.5x", 0.0)
    e_half_base = baseline.band_energies.get("0.5x", 0.0) + baseline.band_energies.get("1.5x", 0.0)
    m_half_now = current.band_bin_counts.get("0.5x", 0) + current.band_bin_counts.get("1.5x", 0)
    m_half_base = baseline.band_bin_counts.get("0.5x", 0) + baseline.band_bin_counts.get("1.5x", 0)
    delta_half = compute_noise_clamped_delta_db(
        e_half_now,
        e_half_base,
        m_half_now,
        current.df_hz,
        n_base,
        bin_count_base=m_half_base if m_half_base > 0 else m_half_now,
        df_hz_base=baseline.df_hz,
    )

    delta_broadband = compute_noise_clamped_delta_db(
        current.broadband_energy,
        baseline.broadband_energy,
        current.broadband_bin_count,
        current.df_hz,
        n_base,
        bin_count_base=baseline.broadband_bin_count,
        df_hz_base=baseline.df_hz,
    )

    feats: dict[str, float] = {
        "delta_1x_db": delta_1x,
        "delta_2x_db": delta_2x,
        "delta_2x_minus_1x_db": delta_2x - delta_1x,
        "delta_sub_db": delta_sub,
        "delta_half_orders_db": delta_half,
        "delta_broadband_db": delta_broadband,
    }

    if tier in (TIER_3X, TIER_4X):
        delta_3x = _band_delta("3x")
        delta_4x = _band_delta("4x") if tier == TIER_4X else 0.0
        e1x_now = current.band_energies.get("1x", 0.0)
        harmonics_to_check = [("2x", delta_2x), ("3x", delta_3x)]
        if tier == TIER_4X:
            harmonics_to_check.append(("4x", delta_4x))
        elevated = sum(
            1
            for label, d_val in harmonics_to_check
            if d_val >= 6.0 and current.band_energies.get(label, 0.0) >= 0.04 * e1x_now
        )
        feats["delta_3x_db"] = delta_3x
        feats["delta_3x_minus_1x_db"] = delta_3x - delta_1x
        feats["elevated_harmonic_count"] = float(elevated)
        if tier == TIER_4X:
            feats["delta_4x_db"] = delta_4x

    return feats


def extract_baseline_relative_features(
    current: OrderBandSummary,
    baseline: OrderBandSummary,
    tier: str,
    *,
    current_y: OrderBandSummary | None = None,
    baseline_y: OrderBandSummary | None = None,
) -> dict[str, float]:
    """Extract tier-aligned zero-NaN baseline-relative delta features (dB).

    When an orthogonal second axis `(current_y, baseline_y)` is supplied, each
    axis is normalized against its own baseline noise floor independently and the
    tier feature dictionary preserves peak directional evidence without blind E_x + E_y
    summation.
    """
    feats_x = _single_axis_relative_features(current, baseline, tier)
    if current_y is None or baseline_y is None:
        return {k: _finite_float(feats_x[k]) for k in FEATURE_NAMES_BY_TIER[tier]}

    feats_y = _single_axis_relative_features(current_y, baseline_y, tier)
    combined: dict[str, float] = {}
    for key in FEATURE_NAMES_BY_TIER[tier]:
        if key == "delta_2x_minus_1x_db":
            combined[key] = _finite_float(combined["delta_2x_db"] - combined["delta_1x_db"])
        elif key == "delta_3x_minus_1x_db":
            combined[key] = _finite_float(combined["delta_3x_db"] - combined["delta_1x_db"])
        else:
            combined[key] = _finite_float(max(feats_x[key], feats_y[key]))
    return combined


def extract_standalone_order_features(
    current: OrderBandSummary,
    tier: str,
) -> dict[str, float]:
    """Extract standalone order ratios & spectral features for baseline-free ablation."""
    if tier not in STANDALONE_FEATURE_NAMES_BY_TIER:
        raise ValueError(f"Unsupported tier '{tier}'. Expected one of {OBSERVABILITY_TIERS}.")

    e1 = max(current.band_energies.get("1x", 0.0), _MIN_PSD_FLOOR)

    def _ratio_db(energy: float) -> float:
        ratio = max(energy, _MIN_PSD_FLOOR) / e1
        return float(np.clip(10.0 * math.log10(ratio), -60.0, 60.0))

    e_sub = current.band_energies.get("sub", 0.0)
    e_half = current.band_energies.get("0.5x", 0.0) + current.band_energies.get("1.5x", 0.0)

    feats: dict[str, float] = {
        "ratio_2x_1x_db": _ratio_db(current.band_energies.get("2x", 0.0)),
        "ratio_sub_1x_db": _ratio_db(e_sub),
        "ratio_half_1x_db": _ratio_db(e_half),
        "prominence_1x_db": _finite_float(current.prominence_1x_db),
        "spectral_entropy": _finite_float(current.spectral_entropy),
    }
    if tier in (TIER_3X, TIER_4X):
        feats["ratio_3x_1x_db"] = _ratio_db(current.band_energies.get("3x", 0.0))
    if tier == TIER_4X:
        feats["ratio_4x_1x_db"] = _ratio_db(current.band_energies.get("4x", 0.0))
    return feats


def physics_rule_ranker(
    features: Mapping[str, float],
    tier: str,
) -> dict[str, float]:
    """Deterministic 5-line physics rule baseline returning normalized mechanism scores."""
    mechanisms = supported_mechanisms_for_tier(tier)
    d1 = float(features.get("delta_1x_db", 0.0))
    d2 = float(features.get("delta_2x_db", 0.0))
    d2m1 = float(features.get("delta_2x_minus_1x_db", d2 - d1))
    d3 = float(features.get("delta_3x_db", 0.0))
    d_half = float(features.get("delta_half_orders_db", 0.0))
    elev = float(features.get("elevated_harmonic_count", 0.0))

    raw = {
        "unbalance": max(d1, 0.0) - 0.5 * max(d2m1, 0.0) - 0.5 * max(d3 - d1, 0.0),
        "misalignment": 0.7 * max(d2, 0.0) + 1.0 * max(d2m1, 0.0) - 0.4 * max(d_half - 6.0, 0.0),
        "looseness": 0.7 * max(d3, 0.0) + 0.8 * max(d_half, 0.0) + 4.0 * max(elev - 1.0, 0.0),
    }
    logits = np.array([raw[m] / 4.0 for m in mechanisms], dtype=np.float64)
    logits = logits - float(np.max(logits))
    exp_l = np.exp(logits)
    probs = np.clip(exp_l / float(np.sum(exp_l)), 1e-12, 1.0)
    probs = probs / float(np.sum(probs))
    return {m: float(p) for m, p in zip(mechanisms, probs)}


def _finite_float(value: float) -> float:
    val = float(value)
    return val if math.isfinite(val) else 0.0


def order_band_summary_to_dict(summary: OrderBandSummary) -> dict[str, Any]:
    """Serialize an OrderBandSummary dataclass to a JSON-compatible dict."""
    return {
        "nominal_f1_hz": float(summary.nominal_f1_hz),
        "f1_refined_hz": float(summary.f1_refined_hz),
        "noise_floor_psd": float(summary.noise_floor_psd),
        "band_energies": {str(k): float(v) for k, v in summary.band_energies.items()},
        "band_bin_counts": {str(k): int(v) for k, v in summary.band_bin_counts.items()},
        "prominence_1x_db": float(summary.prominence_1x_db),
        "prominence_2x_db": (
            float(summary.prominence_2x_db) if summary.prominence_2x_db is not None else None
        ),
        "broadband_energy": float(summary.broadband_energy),
        "tier": summary.tier,
        "df_hz": float(summary.df_hz),
        "f_usable_hz": float(summary.f_usable_hz),
        "f_min_hz": float(summary.f_min_hz),
        "broadband_bin_count": int(summary.broadband_bin_count),
        "spectral_entropy": float(summary.spectral_entropy),
    }


def order_band_summary_from_dict(data: Mapping[str, Any]) -> OrderBandSummary:
    """Reconstruct an OrderBandSummary dataclass from a serialized dictionary."""
    prom2_raw = data.get("prominence_2x_db")
    return OrderBandSummary(
        nominal_f1_hz=float(data["nominal_f1_hz"]),
        f1_refined_hz=float(data["f1_refined_hz"]),
        noise_floor_psd=float(data["noise_floor_psd"]),
        band_energies={str(k): float(v) for k, v in dict(data.get("band_energies", {})).items()},
        band_bin_counts={str(k): int(v) for k, v in dict(data.get("band_bin_counts", {})).items()},
        prominence_1x_db=float(data["prominence_1x_db"]),
        prominence_2x_db=float(prom2_raw) if prom2_raw is not None else None,
        broadband_energy=float(data["broadband_energy"]),
        tier=str(data["tier"]) if data.get("tier") is not None else None,
        df_hz=float(data["df_hz"]),
        f_usable_hz=float(data["f_usable_hz"]),
        f_min_hz=float(data.get("f_min_hz", 2.0)),
        broadband_bin_count=int(data["broadband_bin_count"]),
        spectral_entropy=float(data.get("spectral_entropy", 1.0)),
    )


def aggregate_order_band_summaries(
    summaries: Sequence[OrderBandSummary],
) -> OrderBandSummary:
    """Compute element-wise median baseline OrderBandSummary across healthy reference runs."""
    if not summaries:
        raise ValueError("Cannot aggregate an empty sequence of OrderBandSummary records.")
    if len(summaries) == 1:
        return summaries[0]

    shared_bands: list[str] = []
    first_keys = list(summaries[0].band_energies.keys())
    for key in first_keys:
        if all(key in s.band_energies for s in summaries):
            shared_bands.append(key)

    band_energies = {
        key: float(np.median([s.band_energies[key] for s in summaries]))
        for key in shared_bands
    }
    band_bin_counts = {
        key: int(max(1, round(float(np.median([s.band_bin_counts.get(key, 1) for s in summaries])))))
        for key in shared_bands
    }
    prom2_vals = [s.prominence_2x_db for s in summaries if s.prominence_2x_db is not None]
    nominal_f1 = float(np.median([s.nominal_f1_hz for s in summaries]))
    f_usable = float(min(s.f_usable_hz for s in summaries))

    return OrderBandSummary(
        nominal_f1_hz=nominal_f1,
        f1_refined_hz=float(np.median([s.f1_refined_hz for s in summaries])),
        noise_floor_psd=float(np.median([s.noise_floor_psd for s in summaries])),
        band_energies=band_energies,
        band_bin_counts=band_bin_counts,
        prominence_1x_db=float(np.median([s.prominence_1x_db for s in summaries])),
        prominence_2x_db=float(np.median(prom2_vals)) if prom2_vals else None,
        broadband_energy=float(np.median([s.broadband_energy for s in summaries])),
        tier=tier_for_frequency_budget(nominal_f1 * 60.0, f_usable),
        df_hz=float(np.median([s.df_hz for s in summaries])),
        f_usable_hz=f_usable,
        f_min_hz=float(max(s.f_min_hz for s in summaries)),
        broadband_bin_count=int(
            max(1, round(float(np.median([s.broadband_bin_count for s in summaries]))))
        ),
        spectral_entropy=float(np.median([s.spectral_entropy for s in summaries])),
    )
