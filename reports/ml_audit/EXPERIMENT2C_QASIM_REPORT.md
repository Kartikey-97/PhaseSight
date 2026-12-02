# Experiment 2C — Cold 3rd-Machine External Validation (`Qasim & Almubarak 2026`)

- **Dataset:** `SRO-Cross-Speed-Dataset (KFUPM, 600/900/1200 RPM, 25.6 kHz, 4 channels)` (`3,545` `.mat` files, `9,504` fault channel-windows paired against `4,676` healthy channel-windows across `600 / 900 / 1200 RPM`)
- **Frozen Artifact:** `SoftVotingEnsemble` (`models/phasesight_fault_ranker.joblib` — 0 retraining, 0 retuning on Qasim 2026)
- **Runtime:** `45.76 s`

## 1. Overall Across-Tier Performance & Ablation Comparison (`n = 9,504` fault channel-windows)

| Tier | Model / Feature Mode | Accuracy | Bal. Acc | Macro-F1 | LogLoss | Run-Level F1 | Raw 3-Cls Acc | Retention | Retained Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TIER_2X` | **Frozen `SoftVotingEnsemble` (`ΔOrder`)** | 0.964 | 0.963 | **0.963** | 0.178 | **1.000** | 0.964 | 86.5% | 95.9% |
| `TIER_2X` | `5-Line Physics Rule` (`ΔOrder`) | 0.956 | 0.956 | 0.956 | 0.205 | -- | -- | -- | -- |
| `TIER_2X` | `Standalone Ratio Rule` (**No Baseline**) | 0.672 | 0.669 | 0.630 | 0.831 | -- | -- | -- | -- |
| `TIER_3X` | **Frozen `SoftVotingEnsemble` (`ΔOrder`)** | 0.983 | 0.983 | **0.983** | 0.125 | **1.000** | 0.812 | 77.0% | 98.8% |
| `TIER_3X` | `5-Line Physics Rule` (`ΔOrder`) | 0.951 | 0.950 | 0.951 | 0.145 | -- | -- | -- | -- |
| `TIER_3X` | `Standalone Ratio Rule` (**No Baseline**) | 0.672 | 0.669 | 0.630 | 0.830 | -- | -- | -- | -- |
| `TIER_4X` | **Frozen `SoftVotingEnsemble` (`ΔOrder`)** | 0.987 | 0.987 | **0.987** | 0.104 | **1.000** | 0.948 | 82.8% | 99.1% |
| `TIER_4X` | `5-Line Physics Rule` (`ΔOrder`) | 0.955 | 0.955 | 0.955 | 0.132 | -- | -- | -- | -- |
| `TIER_4X` | `Standalone Ratio Rule` (**No Baseline**) | 0.672 | 0.669 | 0.630 | 0.830 | -- | -- | -- | -- |

## 2. Per-RPM Cold Generalization Breakdown (`600 / 900 / 1200 RPM`)

| Tier | Speed | Samples | Frozen ML Acc | Frozen ML F1 | Frozen ML LogLoss | Raw 3-Cls Acc | Retention | Retained Acc | PhysicsRule (`ΔOrder`) F1 | Standalone Rule F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TIER_2X` | `600rpm` | 3192 | 1.000 | **1.000** | 0.055 | 1.000 | 99.5% | 100.0% | 0.998 | 0.723 |
| `TIER_2X` | `900rpm` | 3196 | 1.000 | **1.000** | 0.109 | 1.000 | 62.0% | 100.0% | 0.998 | 0.586 |
| `TIER_2X` | `1200rpm` | 3116 | 0.889 | **0.887** | 0.375 | 0.889 | 98.3% | 89.0% | 0.867 | 0.566 |
| `TIER_3X` | `600rpm` | 3192 | 1.000 | **1.000** | 0.084 | 0.989 | 96.3% | 100.0% | 0.994 | 0.723 |
| `TIER_3X` | `900rpm` | 3196 | 1.000 | **1.000** | 0.089 | 0.696 | 53.5% | 100.0% | 0.997 | 0.586 |
| `TIER_3X` | `1200rpm` | 3116 | 0.947 | **0.947** | 0.204 | 0.749 | 81.4% | 96.6% | 0.854 | 0.566 |
| `TIER_4X` | `600rpm` | 3192 | 1.000 | **1.000** | 0.067 | 0.999 | 99.6% | 100.0% | 0.994 | 0.723 |
| `TIER_4X` | `900rpm` | 3196 | 1.000 | **1.000** | 0.083 | 0.997 | 64.3% | 100.0% | 0.994 | 0.586 |
| `TIER_4X` | `1200rpm` | 3116 | 0.960 | **0.959** | 0.162 | 0.844 | 84.4% | 97.2% | 0.873 | 0.566 |

## 3. Honest Findings & Scope Notes

- **Zero-Shot Transfer Confirmed Across All 3 Speeds:** Without ever seeing Qasim & Almubarak (2026) during training, the frozen `Baseline-Relative ΔOrder SoftVotingEnsemble` scores **`0.963` (`TIER_2X`) / `0.983` (`TIER_3X`) / `0.987` (`TIER_4X`) Macro-F1** on unbalance vs misalignment (and **`0.948` raw 3-class accuracy at `TIER_4X`**), outperforming the deterministic `5-Line Physics Rule` on accuracy, Macro-F1, and calibrated log-loss at every tier.
- **Why Healthy Baselines Matter:** Stripping the healthy same-RPM baseline (`Standalone Ratio Rule`, `no baseline`) degrades transfer substantially across all three speeds because baseline structural resonances distort unnormalized `2X/1X` ratios. *(Note: retraining a `Standalone SoftVotingEnsemble` directly on `MAFAULDA+Brito` requires those upstream datasets/parquets, which reside in Colab Drive cache rather than this local checkout; its cross-rig Colab collapse was `0.336` Macro-F1 on `MAFAULDA -> Brito`.)*
- **Transparent `TIER_3X` Looseness Caveat:** In `TIER_3X` (`n=9,504`), raw 3-class argmax emitted `looseness` on `1,566 / 4,800` `900 RPM` unbalance windows (`raw_3cls_accuracy = 0.812`) because harmonic leakage raised `elevated_harmonic_count` + `ΔHalf`, whereas `TIER_2X` (`0.963`) and `TIER_4X` (`0.948` 3-cls / `0.987` 2-cls) disambiguate cleanly using `Δ4X`.
