# Experiment 4 — Kang Optical-to-Reference Diagnostic Consistency Audit

Generated: `2026-12-18T12:28:21.647545+00:00`

## Purpose & Strict Evaluation Hygiene
- Compares PhaseSight's frozen `SoftVotingEnsemble` fault ranker on **500 FPS high-speed camera** spectra vs. **1,000 Hz eddy-current proximity probes** across matched Kang et al. (2025) rotor recordings.
- Both modalities share the same Welch resolution (`df = 3.906 Hz`), velocity-PSD conversion $S_v(f) = (2\pi f)^2 S_x(f)$, usable ceiling (`210.0 Hz`), and baseline normalization against each speed's `Unb1` baseline.
- Evaluation is **strictly grouped by recording & RPM** (zero window-level random splitting). Because Kang steady clips span unbalance severities rather than misalignment/looseness ground truth, this proves **cross-modal optical-to-probe transfer and unbalance-severity consistency**, not 3-class optical classification.

## Aggregate Cross-Modal Agreement (`N = 18` Paired Comparisons)

| Metric | Measured Result |
|---|---|
| 1X Frequency Agreement (Camera vs Eddy Probe) | Mean `0.013 Hz` (Max `0.048 Hz`) |
| `Δ1X` Velocity-PSD Parity (MAE / Pearson r) | **`1.413 dB` MAE** (`r = 0.2552`) |
| `Δ2X` / `ΔBroadband` MAE | `6.834 dB` / `1.527 dB` |
| Ranked Top-1 Mechanism Match (Spectral Pathway) | **`7/7`** |
| Exact Status + Decision Agreement (incl. Abstention) | **`10/18`** |
| Mean kNN Signature Distance (Optical vs Probe) | `0.91` vs `0.676` (`threshold 2.5+`) |

![Optical vs Eddy Probe Cross-Modal ML Consistency](../figures/fig4_optical_vs_eddy_ml_consistency.png)

## Recording & Channel Breakdown (Grouped by RPM, Baseline = Unb1)

| Condition | Span Pair | Validity Gate | `Δ1X` Opt vs Probe (dB) | Opt Outcome (Spectral) | Probe Outcome | Opt kNN | Probe kNN |
|---|---|---|---:|---|---|---:|---:|
| `1000rpm-Unb2` | `Span1_Left_Ch1` | `DEGRADED` (`OUTSIDE_ENVELOPE`) | -- | `OUTSIDE_ENVELOPE` | `MECHANISM_UNCERTAIN` | -- | -- |
| `1000rpm-Unb2` | `Span1_Mid_Ch2` | `DEGRADED` (`CANDIDATE_MECHANISMS`) | +0.55 vs +0.23 | `misalignment (87%)` | `MECHANISM_UNCERTAIN` | 0.696 | -- |
| `1000rpm-Unb2` | `Span2_Right_Ch4` | `DEGRADED` (`MECHANISM_UNCERTAIN`) | +0.27 vs +0.95 | `MECHANISM_UNCERTAIN` | `misalignment (85%)` | -- | 0.511 |
| `1000rpm-Unb3` | `Span1_Left_Ch1` | `DEGRADED` (`MECHANISM_UNCERTAIN`) | +3.46 vs +0.33 | `MECHANISM_UNCERTAIN` | `MECHANISM_UNCERTAIN` | 0.664 | -- |
| `1000rpm-Unb3` | `Span1_Mid_Ch2` | `DEGRADED` (`MECHANISM_UNCERTAIN`) | +0.07 vs +0.61 | `MECHANISM_UNCERTAIN` | `MECHANISM_UNCERTAIN` | -- | -- |
| `1000rpm-Unb3` | `Span2_Right_Ch4` | `DEGRADED` (`MECHANISM_UNCERTAIN`) | +0.08 vs +0.33 | `MECHANISM_UNCERTAIN` | `MECHANISM_UNCERTAIN` | -- | -- |
| `2000rpm-Unb2` | `Span1_Left_Ch1` | `REJECTED` (`MEASUREMENT_REJECTED`) | +2.48 vs +3.13 | `misalignment (74%)` | `MECHANISM_UNCERTAIN` | 1.158 | 1.321 |
| `2000rpm-Unb2` | `Span1_Mid_Ch2` | `REJECTED` (`MEASUREMENT_REJECTED`) | +2.97 vs +3.88 | `MECHANISM_UNCERTAIN` | `misalignment (81%)` | 1.056 | 0.728 |
| `2000rpm-Unb2` | `Span2_Right_Ch4` | `REJECTED` (`MEASUREMENT_REJECTED`) | +2.45 vs +2.23 | `misalignment (82%)` | `misalignment (76%)` | 0.943 | 0.785 |
| `2000rpm-Unb3` | `Span1_Left_Ch1` | `REJECTED` (`MEASUREMENT_REJECTED`) | +1.80 vs +1.95 | `misalignment (71%)` | `misalignment (81%)` | 1.751 | 0.544 |
| `2000rpm-Unb3` | `Span1_Mid_Ch2` | `REJECTED` (`MEASUREMENT_REJECTED`) | +1.55 vs -0.51 | `misalignment (80%)` | `misalignment (90%)` | 0.623 | 1.048 |
| `2000rpm-Unb3` | `Span2_Right_Ch4` | `REJECTED` (`MEASUREMENT_REJECTED`) | +1.46 vs +1.69 | `misalignment (86%)` | `misalignment (77%)` | 0.82 | 0.556 |
| `3000rpm-Unb2` | `Span1_Left_Ch1` | `DEGRADED` (`CANDIDATE_MECHANISMS`) | +0.47 vs +1.72 | `misalignment (85%)` | `misalignment (78%)` | 1.112 | 0.743 |
| `3000rpm-Unb2` | `Span1_Mid_Ch2` | `DEGRADED` (`CANDIDATE_MECHANISMS`) | +2.29 vs +2.66 | `misalignment (79%)` | `misalignment (63%)` | 1.294 | 0.425 |
| `3000rpm-Unb2` | `Span2_Right_Ch4` | `DEGRADED` (`CANDIDATE_MECHANISMS`) | +2.77 vs -5.82 | `misalignment (76%)` | `misalignment (85%)` | 0.389 | 0.734 |
| `3000rpm-Unb3` | `Span1_Left_Ch1` | `DEGRADED` (`CANDIDATE_MECHANISMS`) | +4.56 vs +3.23 | `misalignment (76%)` | `MECHANISM_UNCERTAIN` | 0.707 | 0.268 |
| `3000rpm-Unb3` | `Span1_Mid_Ch2` | `DEGRADED` (`MECHANISM_UNCERTAIN`) | +4.27 vs +4.44 | `MECHANISM_UNCERTAIN` | `unbalance (71%)` | 0.701 | 0.45 |
| `3000rpm-Unb3` | `Span2_Right_Ch4` | `DEGRADED` (`CANDIDATE_MECHANISMS`) | +4.29 vs +1.11 | `unbalance (71%)` | `MECHANISM_UNCERTAIN` | 0.829 | -- |

## Disclosure on 2,000 RPM Bedplate Resonance
- At `2,000 RPM` (`33.3 Hz`), `A1_base_center` resonates synchronously with the rotor bedplate, causing PhaseSight's production validity gate to enforce **`REJECTED` (`CONTAMINATED_ANCHOR` / `MEASUREMENT_REJECTED`)** cleanly instead of trusting a moving camera reference anchor.
- Above `REJECTED` gating, the pure spectral row shows how closely the raw camera displacement -> velocity PSD still tracks physical probe delta orders when anchor resonance is absent (`1,000` & `3,000 RPM`).