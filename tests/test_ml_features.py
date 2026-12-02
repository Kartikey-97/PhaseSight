"""Unit tests for phasesight.ml observability gating and baseline-relative features."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phasesight.ml import (
    FEATURE_NAMES_BY_TIER,
    STANDALONE_FEATURE_NAMES_BY_TIER,
    TIER_2X,
    TIER_3X,
    TIER_4X,
    check_ml_observability,
    extract_baseline_relative_features,
    extract_order_band_summary,
    extract_standalone_order_features,
    physics_rule_ranker,
)


def _make_line_spectrum(
    *,
    f_max: float = 120.0,
    df: float = 0.25,
    f1: float = 20.0,
    noise_level: float = 1e-4,
    orders: dict[float, float] | None = None,
    sub_level: float | None = None,
    broadband_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a deterministic synthetic spectrum with controlled order energies."""
    freqs = np.arange(0.0, f_max + 0.5 * df, df, dtype=np.float64)
    psd = np.full_like(freqs, noise_level * broadband_scale)
    if sub_level is not None:
        sub_mask = (freqs >= max(2.0, 0.30 * f1)) & (freqs <= 0.38 * f1)
        psd[sub_mask] = sub_level
    if orders:
        for mult, val in orders.items():
            idx = int(np.argmin(np.abs(freqs - mult * f1)))
            psd[idx] = val
    return freqs, psd


def test_observability_gate_rejects_ineligible_cases():
    # 1. Contaminated signal (flag or status)
    d_contam = check_ml_observability(
        signal_quality="VALID",
        anchor_contaminated=True,
        nominal_rpm=1200.0,
        f_usable_hz=120.0,
        prominence_1x_db=18.0,
    )
    assert not d_contam.eligible
    assert d_contam.tier is None
    assert "contamination" in d_contam.reason.lower()

    d_contam_status = check_ml_observability(
        signal_quality="CONTAMINATED",
        anchor_contaminated=False,
        nominal_rpm=1200.0,
        f_usable_hz=120.0,
        prominence_1x_db=18.0,
    )
    assert not d_contam_status.eligible

    # 2. LOW_SIGNAL rejected
    d_low_sig = check_ml_observability(
        signal_quality="LOW_SIGNAL",
        anchor_contaminated=False,
        nominal_rpm=1200.0,
        f_usable_hz=120.0,
        prominence_1x_db=18.0,
    )
    assert not d_low_sig.eligible

    # 3. Unset / non-positive RPM rejected
    for bad_rpm in (None, 0.0, -600.0, float("nan")):
        d_rpm = check_ml_observability(
            signal_quality="VALID",
            anchor_contaminated=False,
            nominal_rpm=bad_rpm,
            f_usable_hz=120.0,
            prominence_1x_db=18.0,
        )
        assert not d_rpm.eligible
        assert d_rpm.f1_hz is None

    # 4. 30 FPS @ 1000 RPM (f_usable = 14.25 Hz < 2.3 * 16.67 = 38.33 Hz)
    d_30fps = check_ml_observability(
        signal_quality="VALID",
        anchor_contaminated=False,
        nominal_rpm=1000.0,
        f_usable_hz=14.25,
        prominence_1x_db=20.0,
    )
    assert not d_30fps.eligible
    assert d_30fps.tier is None
    assert d_30fps.supported_mechanisms == []

    # 5. Weak 1X prominence (< 6.0 dB) rejected to prevent noise/noise ratios
    d_weak_1x = check_ml_observability(
        signal_quality="VALID",
        anchor_contaminated=False,
        nominal_rpm=1000.0,
        f_usable_hz=120.0,
        prominence_1x_db=5.5,
    )
    assert not d_weak_1x.eligible
    assert "6.0" in d_weak_1x.reason


def test_observability_tiers_and_supported_mechanisms():
    f1 = 1200.0 / 60.0  # 20.0 Hz

    d2 = check_ml_observability(
        signal_quality="VALID",
        nominal_rpm=1200.0,
        f_usable_hz=2.3 * f1,  # 46.0 Hz -> TIER_2X
        prominence_1x_db=12.0,
    )
    assert d2.eligible
    assert d2.tier == TIER_2X
    assert d2.supported_mechanisms == ["unbalance", "misalignment"]

    d3 = check_ml_observability(
        signal_quality="VALID",
        nominal_rpm=1200.0,
        f_usable_hz=3.3 * f1,  # 66.0 Hz -> TIER_3X
        prominence_1x_db=12.0,
    )
    assert d3.eligible
    assert d3.tier == TIER_3X
    assert d3.supported_mechanisms == ["unbalance", "misalignment", "looseness"]

    d4 = check_ml_observability(
        signal_quality="VALID",
        nominal_rpm=1200.0,
        f_usable_hz=4.3 * f1,  # 86.0 Hz -> TIER_4X
        prominence_1x_db=12.0,
    )
    assert d4.eligible
    assert d4.tier == TIER_4X
    assert d4.supported_mechanisms == ["unbalance", "misalignment", "looseness"]


def test_scale_invariance_constant_and_transfer_function():
    """Multiplying psd_now & psd_base by c=1e6 or |H(f)|^2=(2*pi*f)^4 preserves delta_db."""
    f1 = 20.0
    f_usable = 100.0
    freqs, psd_base = _make_line_spectrum(
        f_max=110.0,
        df=0.25,
        f1=f1,
        noise_level=1e-10,
        orders={0.5: 0.02, 1.0: 0.50, 1.5: 0.01, 2.0: 0.04, 3.0: 0.02, 4.0: 0.01},
        sub_level=0.005,
        broadband_scale=1.0,
    )
    _, psd_now = _make_line_spectrum(
        f_max=110.0,
        df=0.25,
        f1=f1,
        noise_level=1e-10,
        orders={0.5: 0.08, 1.0: 1.00, 1.5: 0.04, 2.0: 0.40, 3.0: 0.18, 4.0: 0.09},
        sub_level=0.020,
        broadband_scale=2.5,
    )

    sum_base = extract_order_band_summary(freqs, psd_base, nominal_rpm=1200.0, f_usable_hz=f_usable)
    sum_now = extract_order_band_summary(freqs, psd_now, nominal_rpm=1200.0, f_usable_hz=f_usable)
    feats_orig = extract_baseline_relative_features(sum_now, sum_base, TIER_4X)

    # 1. Constant scale factor c = 1e6 -> all 10 features identical within < 1e-6
    sum_base_c = extract_order_band_summary(freqs, psd_base * 1e6, nominal_rpm=1200.0, f_usable_hz=f_usable)
    sum_now_c = extract_order_band_summary(freqs, psd_now * 1e6, nominal_rpm=1200.0, f_usable_hz=f_usable)
    feats_c = extract_baseline_relative_features(sum_now_c, sum_base_c, TIER_4X)
    for k in FEATURE_NAMES_BY_TIER[TIER_4X]:
        assert abs(feats_c[k] - feats_orig[k]) < 1e-6, f"Constant scale drift on {k}"

    # 2. Arbitrary transfer function |H(f)|^2 = (2*pi*f)^4 (displacement <-> accelerometer)
    h2 = np.maximum((2.0 * np.pi * freqs) ** 4, 1.0)
    sum_base_h = extract_order_band_summary(freqs, psd_base * h2, nominal_rpm=1200.0, f_usable_hz=f_usable)
    sum_now_h = extract_order_band_summary(freqs, psd_now * h2, nominal_rpm=1200.0, f_usable_hz=f_usable)
    feats_h = extract_baseline_relative_features(sum_now_h, sum_base_h, TIER_4X)
    for k in FEATURE_NAMES_BY_TIER[TIER_4X]:
        assert abs(feats_h[k] - feats_orig[k]) < 1e-6, (
            f"Transfer-function scale drift on {k}: {feats_h[k]} vs {feats_orig[k]}"
        )


def test_noise_floor_clamping_prevents_exploding_deltas():
    """Pure background noise near or below baseline floor returns 0.0 dB deltas."""
    rng = np.random.default_rng(7)
    freqs = np.arange(0.0, 100.0, 0.25, dtype=np.float64)
    # Weak background floor everywhere with fluctuations strictly <= noise_level
    psd_base = 1e-4 * rng.uniform(0.5, 1.0, size=len(freqs))
    psd_now = 1e-4 * rng.uniform(0.1, 0.9, size=len(freqs))
    # Set non-order background bins equal so median baseline floor dominates weak band averages
    psd_base_quiet = np.full_like(freqs, 1e-4)
    psd_now_quiet = np.full_like(freqs, 1e-4)
    # Lower 2x/3x below floor in both -> clamped to 1.0 SNR -> 0.0 dB delta (never +/-inf)
    mask_2x = np.abs(freqs - 40.0) <= 1.6
    psd_base_quiet[mask_2x] = 1e-9
    psd_now_quiet[mask_2x] = 1e-12

    s_base = extract_order_band_summary(freqs, psd_base_quiet, nominal_rpm=1200.0, f_usable_hz=90.0)
    s_now = extract_order_band_summary(freqs, psd_now_quiet, nominal_rpm=1200.0, f_usable_hz=90.0)
    feats = extract_baseline_relative_features(s_now, s_base, TIER_4X)
    assert feats["delta_2x_db"] == pytest.approx(0.0, abs=1e-12)
    assert all(math.isfinite(v) for v in feats.values())

    # Random noise strictly at/below median baseline floor also yields bounded zero-NaN deltas
    sb = extract_order_band_summary(freqs, psd_base, nominal_rpm=1200.0, f_usable_hz=90.0)
    sn = extract_order_band_summary(freqs, psd_now, nominal_rpm=1200.0, f_usable_hz=90.0)
    feats_rng = extract_baseline_relative_features(sn, sb, TIER_4X)
    assert all(math.isfinite(v) for v in feats_rng.values())
    assert abs(feats_rng["delta_2x_db"]) < 1.5


def test_zero_nan_across_all_tiers_and_degenerate_zeros():
    freqs = np.arange(0.0, 120.0, 0.5, dtype=np.float64)
    psd_zeros = np.zeros_like(freqs)

    for tier, mult in ((TIER_2X, 2.35), (TIER_3X, 3.35), (TIER_4X, 4.35)):
        f_usable = mult * 20.0
        sb = extract_order_band_summary(freqs, psd_zeros, nominal_rpm=1200.0, f_usable_hz=f_usable)
        sn = extract_order_band_summary(freqs, psd_zeros, nominal_rpm=1200.0, f_usable_hz=f_usable)
        feats = extract_baseline_relative_features(sn, sb, tier)
        assert tuple(feats.keys()) == FEATURE_NAMES_BY_TIER[tier]
        assert all(math.isfinite(v) and v == 0.0 for v in feats.values())

        standalone = extract_standalone_order_features(sn, tier)
        assert tuple(standalone.keys()) == STANDALONE_FEATURE_NAMES_BY_TIER[tier]
        assert all(math.isfinite(v) for v in standalone.values())


def test_f1_refinement_and_3db_fallback():
    """Refines f1 within +/-5% when peak >= 3 dB, falls back to nominal when < 3 dB."""
    nominal_rpm = 1200.0  # nominal f1 = 20.0 Hz
    freqs, psd_strong = _make_line_spectrum(
        f_max=100.0, df=0.25, f1=20.75, noise_level=1e-4, orders={1.0: 0.5, 2.0: 0.1}
    )
    summary_refined = extract_order_band_summary(
        freqs, psd_strong, nominal_rpm=nominal_rpm, f_usable_hz=90.0
    )
    assert summary_refined.f1_refined_hz == pytest.approx(20.75, abs=1e-6)

    # Weak ripple (< 3 dB above floor) at 20.75 Hz -> falls back cleanly to nominal 20.0 Hz
    _, psd_weak = _make_line_spectrum(
        f_max=100.0, df=0.25, f1=20.75, noise_level=1.0, orders={1.0: 1.4}  # +1.46 dB < 3 dB
    )
    summary_fallback = extract_order_band_summary(
        freqs, psd_weak, nominal_rpm=nominal_rpm, f_usable_hz=90.0
    )
    assert summary_fallback.f1_refined_hz == pytest.approx(20.0, abs=1e-6)


def test_dual_axis_preserves_directional_misalignment_without_summation_dilution():
    f1 = 20.0
    freqs, px_base = _make_line_spectrum(
        f_max=100.0, f1=f1, noise_level=1e-4, orders={1.0: 0.1, 2.0: 0.01}
    )
    # High noise on X baseline (0.01) would dilute Y signal under blind E_x + E_y sum
    _, px_base_noisy = _make_line_spectrum(
        f_max=100.0, f1=f1, noise_level=1e-2, orders={1.0: 0.1, 2.0: 0.02}
    )
    _, px_now = _make_line_spectrum(
        f_max=100.0, f1=f1, noise_level=1e-2, orders={1.0: 0.1, 2.0: 0.02}
    )
    _, py_base = _make_line_spectrum(
        f_max=100.0, f1=f1, noise_level=1e-4, orders={1.0: 0.1, 2.0: 0.01}
    )
    _, py_now = _make_line_spectrum(
        f_max=100.0, f1=f1, noise_level=1e-4, orders={1.0: 0.15, 2.0: 0.40}
    )

    sx_base = extract_order_band_summary(freqs, px_base_noisy, nominal_rpm=1200.0, f_usable_hz=90.0)
    sx_now = extract_order_band_summary(freqs, px_now, nominal_rpm=1200.0, f_usable_hz=90.0)
    sy_base = extract_order_band_summary(freqs, py_base, nominal_rpm=1200.0, f_usable_hz=90.0)
    sy_now = extract_order_band_summary(freqs, py_now, nominal_rpm=1200.0, f_usable_hz=90.0)

    feats = extract_baseline_relative_features(
        sx_now, sx_base, TIER_3X, current_y=sy_now, baseline_y=sy_base
    )
    assert feats["delta_2x_db"] > 12.0
    assert feats["delta_2x_minus_1x_db"] > 8.0


def test_physics_rule_ranker_ranks_expected_fault_mechanisms():
    unb = {
        "delta_1x_db": 14.0,
        "delta_2x_db": 1.0,
        "delta_2x_minus_1x_db": -13.0,
        "delta_sub_db": 0.0,
        "delta_half_orders_db": 0.0,
        "delta_broadband_db": 0.5,
        "delta_3x_db": 0.0,
        "delta_3x_minus_1x_db": -14.0,
        "elevated_harmonic_count": 0.0,
    }
    s_unb = physics_rule_ranker(unb, TIER_3X)
    assert max(s_unb, key=s_unb.get) == "unbalance"
    assert sum(s_unb.values()) == pytest.approx(1.0)

    mis = {
        "delta_1x_db": 2.0,
        "delta_2x_db": 15.0,
        "delta_2x_minus_1x_db": 13.0,
        "delta_sub_db": 0.0,
        "delta_half_orders_db": 0.0,
        "delta_broadband_db": 1.0,
        "delta_3x_db": 4.0,
        "delta_3x_minus_1x_db": 2.0,
        "elevated_harmonic_count": 1.0,
    }
    s_mis = physics_rule_ranker(mis, TIER_2X)
    assert set(s_mis.keys()) == {"unbalance", "misalignment"}
    assert max(s_mis, key=s_mis.get) == "misalignment"
    assert sum(s_mis.values()) == pytest.approx(1.0)

    loo = {
        "delta_1x_db": 3.0,
        "delta_2x_db": 9.0,
        "delta_2x_minus_1x_db": 6.0,
        "delta_sub_db": 4.0,
        "delta_half_orders_db": 12.0,
        "delta_broadband_db": 8.0,
        "delta_3x_db": 14.0,
        "delta_3x_minus_1x_db": 11.0,
        "elevated_harmonic_count": 2.0,
    }
    s_loo = physics_rule_ranker(loo, TIER_3X)
    assert max(s_loo, key=s_loo.get) == "looseness"
    assert sum(s_loo.values()) == pytest.approx(1.0)
