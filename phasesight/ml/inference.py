"""Local CPU ML fault-mechanism inference & deterministic engineering triage.

Runs 100% locally with zero cloud dependencies, combining PhaseSight's
hard optical/observability pre-gates with the trained baseline-relative
SoftVotingEnsemble / RBF-SVM bundle (`models/phasesight_fault_ranker.joblib`)
and physics-aware OOD/margin abstention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping
import warnings

import numpy as np

from phasesight.metrology.validity import ML_DIAGNOSTICS, MeasurementValidity

from .features import (
    FEATURE_NAMES_BY_TIER,
    TIER_2X,
    TIER_3X,
    TIER_4X,
    OrderBandSummary,
    check_ml_observability,
    extract_baseline_relative_features,
    extract_order_band_summary,
    order_band_summary_from_dict,
    order_band_summary_to_dict,
    physics_rule_ranker,
    supported_mechanisms_for_tier,
    tier_for_frequency_budget,
)

STATUS_MEASUREMENT_REJECTED = "MEASUREMENT_REJECTED"
STATUS_OUTSIDE_ENVELOPE = "OUTSIDE_ENVELOPE"
STATUS_WITHIN_BASELINE = "WITHIN_BASELINE"
STATUS_UNKNOWN_FAULT_PATTERN = "UNKNOWN_FAULT_PATTERN"
STATUS_MECHANISM_UNCERTAIN = "MECHANISM_UNCERTAIN"
STATUS_CANDIDATE_MECHANISMS = "CANDIDATE_MECHANISMS"

MECHANISM_LABELS: dict[str, str] = {
    "unbalance": "Rotor Unbalance",
    "misalignment": "Shaft Misalignment",
    "looseness": "Mechanical Looseness",
}

_EXP2A_CITATION = (
    "Exp 2A cross-rig ablation proved baseline-relative ΔOrder features achieve "
    "0.999 Macro-F1 (MAFAULDA -> Brito) vs 0.316–0.498 for standalone spectra."
)


@dataclass
class DiagnosticResult:
    """Structured diagnostic response enforcing strict physical vs model separation."""

    status: str
    physical_evidence: dict[str, Any]
    model_evidence: dict[str, Any]
    recommended_inspection: str
    run_id: str | None = None
    reference_source: str | None = None
    reference_id: str | None = None
    baseline_status: str | None = None
    forced_evaluation: bool = False
    baseline_z_scores: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic result to a JSON-compatible dictionary."""
        return asdict(self)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_model_path(model_path: Path | str | None = None) -> Path:
    """Resolve the trained fault ranker artifact path cleanly."""
    if model_path is not None:
        return Path(model_path)
    env_path = os.environ.get("PHASESIGHT_MODEL_PATH")
    if env_path:
        return Path(env_path)
    repo_candidate = _repo_root() / "models" / "phasesight_fault_ranker.joblib"
    if repo_candidate.is_file():
        return repo_candidate
    return Path("models/phasesight_fault_ranker.joblib")


def resolve_model_card_path(card_path: Path | str | None = None) -> Path:
    """Resolve the exported model card JSON path cleanly."""
    if card_path is not None:
        return Path(card_path)
    env_path = os.environ.get("PHASESIGHT_MODEL_CARD_PATH")
    if env_path:
        return Path(env_path)
    repo_candidate = _repo_root() / "models" / "model_card.json"
    if repo_candidate.is_file():
        return repo_candidate
    return Path("models/model_card.json")


@lru_cache(maxsize=4)
def _load_artifact_cached(resolved_path_str: str) -> dict[str, Any] | None:
    path = Path(resolved_path_str)
    if not path.is_file():
        return None
    try:
        import joblib
    except Exception:
        return None

    with warnings.catch_warnings():
        try:
            from sklearn.exceptions import InconsistentVersionWarning

            warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        except Exception:
            pass
        artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "tiers" not in artifact:
        return None
    return artifact


@lru_cache(maxsize=4)
def _load_model_card_cached(resolved_path_str: str) -> dict[str, Any] | None:
    path = Path(resolved_path_str)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_fault_ranker(
    model_path: Path | str | None = None,
    card_path: Path | str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Lazily load trained joblib ensemble and model card without importing training tools."""
    m_path = resolve_model_path(model_path)
    c_path = resolve_model_card_path(card_path)
    artifact = _load_artifact_cached(str(m_path))
    card = _load_model_card_cached(str(c_path))
    return artifact, card


def get_model_card_info(
    model_path: Path | str | None = None,
    card_path: Path | str | None = None,
) -> dict[str, Any]:
    """Return exported model card metrics enriched with runtime artifact load status."""
    m_path = resolve_model_path(model_path)
    c_path = resolve_model_card_path(card_path)
    artifact, card = load_fault_ranker(m_path, c_path)

    artifact_size_kb = (
        round(float(m_path.stat().st_size) / 1024.0, 2) if m_path.is_file() else 0.0
    )
    supported_tiers = sorted(artifact["tiers"].keys()) if artifact else []
    payload: dict[str, Any] = dict(card) if isinstance(card, dict) else {}
    payload.update(
        {
            "artifact_loaded": artifact is not None,
            "model_source": "trained_rbf_svm" if artifact is not None else "physics_rule_fallback",
            "selected_model": (
                artifact.get("selected_model", "RBF-SVM")
                if artifact is not None
                else "PhysicsRuleFallback"
            ),
            "artifact_size_kb": artifact_size_kb or payload.get("artifact_size_kb"),
            "supported_tiers": supported_tiers or list(FEATURE_NAMES_BY_TIER.keys()),
        }
    )
    return payload


def _build_scope_disclosure(tier: str | None, model_source: str, note: str | None = None) -> str:
    base = (
        "Baseline-relative model trained on accelerometer Velocity PSD benchmarks "
        "(MAFAULDA + Brito V3: 0.999 MAFAULDA->Brito F1, 1.000 Brito installation LOOCV F1, "
        "99.6% TIER_2X ID retention; 30.3%->47.2% all-tier bearing OOD escalation). "
    )
    if tier == TIER_2X:
        base += (
            "TIER_2X (<=3.3X bandwidth) covers rotor unbalance and shaft misalignment only; "
            "Exp 2B OOD audit showed 30.3% bearing-fault and 3.3% unseen-looseness rejection limits in 2X bandwidth. "
        )
    elif tier in (TIER_3X, TIER_4X):
        base += (
            f"{tier} covers unbalance, misalignment, and looseness (trained on n=5 Brito V3 physical rigs per class). "
        )
    if model_source == "physics_rule_fallback":
        base += "Running deterministic physics-rule fallback (trained artifact not loaded). "
    base += (
        "Camera-domain displacement classification beyond accelerometer benchmarks is "
        "experimental pending multi-fault optical ground-truth validation."
    )
    if note:
        base += f" {note}"
    return base


def _apply_clip_for_knn(
    features: Mapping[str, float],
    bundle: Mapping[str, Any],
) -> np.ndarray:
    gate = bundle["ood_gate"]
    knn_cols: list[str] = list(gate["knn_cols"])
    clip_bounds: dict[str, tuple[float | None, float | None]] = gate["clip_bounds"]
    support: dict[str, dict[str, float]] = bundle.get("feature_support", {})
    cfg = bundle.get("abstention_config", {})
    bb_min_rise = float(cfg.get("broadband_rise_min_db", 4.0))

    d_bb = float(features.get("delta_broadband_db", 0.0))
    d2 = float(features.get("delta_2x_db", 0.0))
    d3 = float(features.get("delta_3x_db", 0.0))
    clean_order_growth = d_bb < bb_min_rise and (d2 >= 6.0 or d3 >= 6.0)

    vec = np.array([[float(features.get(col, 0.0)) for col in knn_cols]], dtype=np.float64)
    for idx, col in enumerate(knn_cols):
        lo, hi = clip_bounds.get(col, (None, None))
        if clean_order_growth and hi is None and col in ("delta_half_orders_db", "delta_sub_db"):
            col_sup = support.get(col, {})
            if "high_fence" in col_sup:
                hi = float(col_sup["high_fence"])
        if lo is not None:
            vec[0, idx] = max(vec[0, idx], float(lo))
        if hi is not None:
            vec[0, idx] = min(vec[0, idx], float(hi))
    return vec


def _evaluate_abstention_single(
    features: Mapping[str, float],
    proba: np.ndarray,
    bundle: Mapping[str, Any],
    *,
    top_class: str | None = None,
) -> dict[str, Any]:
    """Run two-part physics-aware abstention + OOD gate on one sample."""
    gate = bundle["ood_gate"]
    cfg = bundle.get("abstention_config", {})
    min_prob = float(cfg.get("min_prob", 0.60))
    min_margin = float(cfg.get("min_margin", 0.18))
    # Enforce >= +6.0 dB dominance margin even if older artifact serialized 3.0 dB
    bb_margin_db = max(float(cfg.get("bb_dominance_margin_db", 6.0)), 6.0)
    quiet_order_max_db = float(cfg.get("quiet_order_max_db", 1.5))
    bb_rise_min_db = float(cfg.get("broadband_rise_min_db", 4.0))

    vec_clipped = np.ascontiguousarray(_apply_clip_for_knn(features, bundle), dtype=np.float64)
    vec_scaled = np.ascontiguousarray(gate["scaler"].transform(vec_clipped), dtype=np.float64)
    dists, _ = gate["nn"].kneighbors(vec_scaled, n_neighbors=int(gate["k_neighbors"]))
    knn_d = float(np.mean(dists[0]))

    p = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    p = p / float(np.sum(p))
    p_sorted = np.sort(p)[::-1]
    max_prob = float(p_sorted[0])
    margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) >= 2 else max_prob

    d1 = float(features.get("delta_1x_db", 0.0))
    d2 = float(features.get("delta_2x_db", 0.0))
    d3 = float(features.get("delta_3x_db", 0.0))
    d_half = float(features.get("delta_half_orders_db", 0.0))
    bb = float(features.get("delta_broadband_db", 0.0))
    bb_p99 = float(gate["bb_p99"])
    knn_thresh = float(gate["knn_dist_p995"])

    sync_orders = [d1, d2] + ([d3] if "delta_3x_db" in features else [])
    all_orders = sync_orders + [d_half]
    max_sync_order = max(sync_orders)
    max_order = max(all_orders)

    unknown_reasons: list[str] = []
    if bb > bb_p99 and bb > max(d1, d2) + bb_margin_db:
        unknown_reasons.append(f"broadband_dominant({bb:.2f}>{max(d1, d2) + bb_margin_db:.2f})")
    if max_order < quiet_order_max_db and bb >= bb_rise_min_db:
        unknown_reasons.append(f"non_order_broadband_rise(ord={max_order:.2f},bb={bb:.2f})")
    elif (
        bb >= bb_rise_min_db
        and max_sync_order < quiet_order_max_db
        and d_half <= bb + 1.5
    ):
        # Uniform broadband elevation lifts baseline-empty half-order bins equally without tonal peaks.
        unknown_reasons.append(
            f"flat_broadband_elevation(sync={max_sync_order:.2f},half={d_half:.2f},bb={bb:.2f})"
        )
    if knn_d > knn_thresh:
        unknown_reasons.append(f"clipped_knn_ood({knn_d:.2f}>{knn_thresh:.2f})")

    uncertain_reasons: list[str] = []
    if max_prob < min_prob:
        uncertain_reasons.append(f"low_prob({max_prob:.2f}<{min_prob:.2f})")
    if margin < min_margin:
        uncertain_reasons.append(f"low_margin({margin:.2f}<{min_margin:.2f})")
    if (
        top_class == "misalignment"
        and d1 >= 2.5
        and d2 <= 1.0
        and (d1 - d2) >= 2.0
    ):
        uncertain_reasons.append(
            f"unconfirmed_2x_misalignment(d2x={d2:+.2f}<=1.0,d1x={d1:+.2f})"
        )

    if unknown_reasons:
        return {
            "abstained": True,
            "label": STATUS_UNKNOWN_FAULT_PATTERN,
            "reason": f"UNKNOWN_FAULT_PATTERN: {'; '.join(unknown_reasons)}",
            "knn_distance": knn_d,
            "knn_threshold": round(float(knn_thresh), 3),
            "max_prob": max_prob,
            "margin": margin,
            "min_prob": round(min_prob, 3),
            "min_margin": round(min_margin, 3),
        }
    if uncertain_reasons:
        return {
            "abstained": True,
            "label": STATUS_MECHANISM_UNCERTAIN,
            "reason": f"MECHANISM_UNCERTAIN: {'; '.join(uncertain_reasons)}",
            "knn_distance": knn_d,
            "knn_threshold": round(float(knn_thresh), 3),
            "max_prob": max_prob,
            "margin": margin,
            "min_prob": round(min_prob, 3),
            "min_margin": round(min_margin, 3),
        }
    return {
        "abstained": False,
        "label": "ACCEPTED",
        "reason": "confident_in_distribution",
        "knn_distance": knn_d,
        "knn_threshold": round(float(knn_thresh), 3),
        "max_prob": max_prob,
        "margin": margin,
        "min_prob": round(min_prob, 3),
        "min_margin": round(min_margin, 3),
    }


def _should_route_quiescent_3x_to_2x(features: Mapping[str, float], tier: str) -> bool:
    """Detect pure-1X / quiescent >=3X patterns where MAFAULDA+Brito TIER_2X SVM is better supported.

    Because Brito V3 only contains n=5 rigs per class and its unbalance fixtures carried
    secondary 2X/3X nonlinearity, Brito-only TIER_3X/4X RBF-SVMs lack support for clean
    single-tone 1X growth without higher harmonics. Routing quiescent >=3X pure-1X shifts
    (both strong >=6 dB and moderate >=2.5 dB when 2X/3X/half-orders are silent) through the
    MAFAULDA+Brito TIER_2X manifold preserves textbook rotordynamic consistency.
    """
    if tier not in (TIER_3X, TIER_4X):
        return False
    d1 = float(features.get("delta_1x_db", 0.0))
    d2 = float(features.get("delta_2x_db", 0.0))
    d3 = float(features.get("delta_3x_db", 0.0))
    d4 = float(features.get("delta_4x_db", 0.0))
    d_half = float(features.get("delta_half_orders_db", 0.0))
    d_sub = float(features.get("delta_sub_db", 0.0))
    elev = float(features.get("elevated_harmonic_count", 0.0))
    strong_pure_1x = (
        d1 >= 6.0
        and elev < 1.0
        and d3 < 4.0
        and d4 < 4.0
        and d_half < 3.0
        and d_sub < 3.0
        and (d2 < 5.0 or (d1 - d2) >= 6.0)
    )
    moderate_pure_1x = (
        d1 >= 2.5
        and d2 <= 1.0
        and d3 <= 1.5
        and d4 <= 2.5
        and d_half <= 2.5
        and d_sub <= 2.5
        and elev < 1.0
    )
    return strong_pure_1x or moderate_pure_1x


def _predict_with_artifact(
    artifact: dict[str, Any],
    features: Mapping[str, float],
    tier: str,
) -> tuple[dict[str, float], dict[str, Any], str | None]:
    routing_note: str | None = None
    target_tier = tier
    native_bundle = artifact["tiers"].get(tier, {})
    is_joint_tier = bool(
        isinstance(native_bundle.get("training_composition"), Mapping)
        and native_bundle["training_composition"].get("mafaulda_counts")
    )
    # Only fall back to TIER_2X quiescent-3X routing when loading legacy Brito-only TIER_3X/4X bundles
    if (
        not is_joint_tier
        and _should_route_quiescent_3x_to_2x(features, tier)
        and TIER_2X in artifact["tiers"]
    ):
        target_tier = TIER_2X
        routing_note = (
            "Higher-order 3X+/half-order cues are quiescent (< 4 dB); ranked within "
            "MAFAULDA+Brito TIER_2X unbalance/misalignment manifold."
        )

    bundle = artifact["tiers"][target_tier]
    feat_names = list(bundle["feature_names"])
    x_arr = np.ascontiguousarray(
        [[float(features.get(col, 0.0)) for col in feat_names]],
        dtype=np.float64,
    )
    raw_proba = np.asarray(bundle["estimator"].predict_proba(x_arr)[0], dtype=np.float64)
    raw_proba = np.clip(raw_proba, 1e-12, 1.0)
    raw_proba = raw_proba / float(np.sum(raw_proba))

    classes = [
        str(c) for c in bundle["label_encoder"].inverse_transform(np.arange(len(raw_proba)))
    ]
    prob_map = {cls: float(p) for cls, p in zip(classes, raw_proba)}
    if target_tier != tier:
        for mech in supported_mechanisms_for_tier(tier):
            prob_map.setdefault(mech, 0.0)

    top_class = classes[int(np.argmax(raw_proba))] if classes else None
    gate_res = _evaluate_abstention_single(features, raw_proba, bundle, top_class=top_class)

    # Guard against piecewise-constant LightGBM threshold cliffs in VotingClassifier when
    # spectral physics shows textbook 2X harmonic dominance (Δ2X>=12 dB, Δ2X-Δ1X>=8 dB)
    # and the continuous RBF-SVM member in-manifold cleanly confirms misalignment (>=60%).
    d1 = float(features.get("delta_1x_db", 0.0))
    d2 = float(features.get("delta_2x_db", 0.0))
    if (
        gate_res["label"] == STATUS_MECHANISM_UNCERTAIN
        and d2 >= 12.0
        and (d2 - d1) >= 8.0
        and hasattr(bundle["estimator"], "named_estimators_")
        and "svm" in bundle["estimator"].named_estimators_
    ):
        svm_est = bundle["estimator"].named_estimators_["svm"]
        svm_proba = np.asarray(svm_est.predict_proba(x_arr)[0], dtype=np.float64)
        svm_proba = np.clip(svm_proba, 1e-12, 1.0)
        svm_proba = svm_proba / float(np.sum(svm_proba))
        svm_top = classes[int(np.argmax(svm_proba))] if classes else None
        if svm_top == "misalignment":
            svm_gate = _evaluate_abstention_single(
                features, svm_proba, bundle, top_class=svm_top
            )
            if not svm_gate["abstained"]:
                prob_map = {cls: float(p) for cls, p in zip(classes, svm_proba)}
                if target_tier != tier:
                    for mech in supported_mechanisms_for_tier(tier):
                        prob_map.setdefault(mech, 0.0)
                gate_res = dict(svm_gate)
                gate_res["reason"] = (
                    f"svm_manifold_consensus: Δ2X={d2:+.1f} dB dominates Δ1X={d1:+.1f} dB "
                    f"(tree boundary split bypassed via continuous RBF-SVM member {svm_gate['max_prob']*100:.1f}%)"
                )

    return prob_map, gate_res, routing_note


def _predict_with_fallback(
    features: Mapping[str, float],
    tier: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    prob_map = physics_rule_ranker(features, tier)
    probs_sorted = sorted(prob_map.values(), reverse=True)
    max_prob = probs_sorted[0]
    margin = probs_sorted[0] - probs_sorted[1] if len(probs_sorted) >= 2 else max_prob

    d1 = float(features.get("delta_1x_db", 0.0))
    d2 = float(features.get("delta_2x_db", 0.0))
    d3 = float(features.get("delta_3x_db", 0.0))
    d_half = float(features.get("delta_half_orders_db", 0.0))
    bb = float(features.get("delta_broadband_db", 0.0))
    max_sync = max([d1, d2] + ([d3] if "delta_3x_db" in features else []))

    if bb >= 4.0 and ((max_sync < 1.5 and d_half <= bb + 1.5) or bb > max(d1, d2) + 8.0):
        gate = {
            "abstained": True,
            "label": STATUS_UNKNOWN_FAULT_PATTERN,
            "reason": f"UNKNOWN_FAULT_PATTERN: non_order_broadband_rise(sync={max_sync:.2f},bb={bb:.2f})",
            "knn_distance": None,
            "knn_threshold": None,
            "max_prob": max_prob,
            "margin": margin,
            "min_prob": 0.60,
            "min_margin": 0.18,
        }
    elif max_prob < 0.60 or margin < 0.18:
        gate = {
            "abstained": True,
            "label": STATUS_MECHANISM_UNCERTAIN,
            "reason": f"MECHANISM_UNCERTAIN: prob={max_prob:.2f}, margin={margin:.2f}",
            "knn_distance": None,
            "knn_threshold": None,
            "max_prob": max_prob,
            "margin": margin,
            "min_prob": 0.60,
            "min_margin": 0.18,
        }
    else:
        gate = {
            "abstained": False,
            "label": "ACCEPTED",
            "reason": "confident_physics_fallback",
            "knn_distance": None,
            "knn_threshold": None,
            "max_prob": max_prob,
            "margin": margin,
            "min_prob": 0.60,
            "min_margin": 0.18,
        }
    return prob_map, gate


_BAND_DISPLAY_ORDER = (
    ("delta_1x_db", "1X Vibration"),
    ("delta_2x_db", "2X Vibration"),
    ("delta_3x_db", "3X Vibration"),
    ("delta_4x_db", "4X Vibration"),
    ("delta_half_orders_db", "Half-Orders"),
    ("delta_broadband_db", "Broadband Energy"),
)


def _compute_feature_sensitivity(
    artifact: dict[str, Any] | None,
    features: Mapping[str, float] | None,
    tier: str | None,
    base_prob_map: Mapping[str, float] | None,
    top_mech: str | None,
    use_svm_member: bool = False,
    elevated_bands: Mapping[str, bool] | None = None,
) -> list[dict[str, Any]]:
    """Compute counterfactual zero-baseline perturbation sensitivity for observable delta features.

    Perturbs each observable feature individually to 0.0 dB (baseline level) and records
    ``delta_prob = P(top | observed) - P(top | feature=0)``. Strictly labeled as local
    model perturbation sensitivity, never causal attribution.
    """
    if not features or not tier:
        return []

    rows: list[dict[str, Any]] = []
    target_tier = tier
    use_artifact = artifact is not None and tier in artifact.get("tiers", {})
    if use_artifact:
        native_bundle = artifact["tiers"].get(tier, {})  # type: ignore[index]
        is_joint = bool(
            isinstance(native_bundle.get("training_composition"), Mapping)
            and native_bundle["training_composition"].get("mafaulda_counts")
        )
        if not is_joint and _should_route_quiescent_3x_to_2x(features, tier) and TIER_2X in artifact["tiers"]:  # type: ignore[index]
            target_tier = TIER_2X

    base_p = float(base_prob_map.get(top_mech, 0.0)) if (base_prob_map and top_mech) else None

    for col, label in _BAND_DISPLAY_ORDER:
        if col not in features:
            continue
        obs_val = float(features[col])
        sens_val: float | None = None
        if base_p is not None and top_mech is not None:
            pert = dict(features)
            pert[col] = 0.0
            pert["delta_2x_minus_1x_db"] = float(pert.get("delta_2x_db", 0.0)) - float(
                pert.get("delta_1x_db", 0.0)
            )
            if "delta_3x_db" in pert:
                pert["delta_3x_minus_1x_db"] = float(pert.get("delta_3x_db", 0.0)) - float(
                    pert.get("delta_1x_db", 0.0)
                )
            if "elevated_harmonic_count" in pert:
                harm_map = {"delta_2x_db": "2x", "delta_3x_db": "3x", "delta_4x_db": "4x"}
                if elevated_bands is not None:
                    new_cnt = sum(
                        1
                        for fn, hk in harm_map.items()
                        if fn in pert and float(pert.get(fn, 0.0)) >= 6.0 and bool(elevated_bands.get(hk, False))
                    )
                    pert["elevated_harmonic_count"] = float(new_cnt)
                elif col in harm_map and obs_val >= 6.0:
                    pert["elevated_harmonic_count"] = max(0.0, float(pert["elevated_harmonic_count"]) - 1.0)
            if use_artifact:
                bundle = artifact["tiers"][target_tier]  # type: ignore[index]
                feat_names = list(bundle["feature_names"])
                x_arr = np.ascontiguousarray(
                    [[float(pert.get(fn, 0.0)) for fn in feat_names]],
                    dtype=np.float64,
                )
                est = bundle["estimator"]
                if use_svm_member and hasattr(est, "named_estimators_") and "svm" in est.named_estimators_:
                    est = est.named_estimators_["svm"]
                p_vec = np.asarray(est.predict_proba(x_arr)[0], dtype=np.float64)
                p_vec = np.clip(p_vec, 1e-12, 1.0)
                p_vec = p_vec / float(np.sum(p_vec))
                classes = [str(c) for c in bundle["label_encoder"].inverse_transform(np.arange(len(p_vec)))]
                p_map = {c: float(v) for c, v in zip(classes, p_vec)}
            else:
                p_map = physics_rule_ranker(pert, tier)
            sens_val = round(base_p - float(p_map.get(top_mech, 0.0)), 4)

        rows.append(
            {
                "feature": col,
                "label": label,
                "delta_db": round(obs_val, 2),
                "sensitivity_delta_prob": sens_val,
            }
        )
    return rows


def _build_evidence_reasoning(
    *,
    status: str,
    tier: str | None,
    phys_evidence: Mapping[str, Any],
    features: Mapping[str, float] | None = None,
    gate_res: Mapping[str, Any] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    delta_rows: list[dict[str, Any]] | None = None,
    rejection_reason: str = "",
) -> dict[str, Any]:
    """Assemble transparent evidence-grounded reasoning and 3-gate Responsible AI summary."""
    is_rej = status == STATUS_MEASUREMENT_REJECTED
    is_out = status == STATUS_OUTSIDE_ENVELOPE
    is_within = status == STATUS_WITHIN_BASELINE
    is_ranked = status == STATUS_CANDIDATE_MECHANISMS

    physics_gate = "LOCKED" if is_rej else "PASS"
    if is_rej:
        ood_gate = "LOCKED"
        ens_gate = "LOCKED"
    elif is_out:
        ood_gate = "PENDING"
        ens_gate = "LOCKED"
    elif is_within:
        ood_gate = "PASS"
        ens_gate = "WITHIN_BASELINE"
    elif is_ranked:
        ood_gate = "PASS"
        ens_gate = "ACTIVE"
    else:
        ood_gate = "ABSTAINED"
        ens_gate = "ABSTAINED"

    knn_d = round(float(gate_res["knn_distance"]), 3) if (gate_res and gate_res.get("knn_distance") is not None) else None
    knn_t = round(float(gate_res["knn_threshold"]), 3) if (gate_res and gate_res.get("knn_threshold") is not None) else None
    top_p = round(float(gate_res["max_prob"]), 4) if (gate_res and gate_res.get("max_prob") is not None) else None
    margin = round(float(gate_res["margin"]), 4) if (gate_res and gate_res.get("margin") is not None) else None
    min_p = float(gate_res["min_prob"]) if (gate_res and gate_res.get("min_prob") is not None) else 0.60
    min_m = float(gate_res["min_margin"]) if (gate_res and gate_res.get("min_margin") is not None) else 0.18

    if delta_rows is None and features is not None:
        delta_rows = _compute_feature_sensitivity(None, features, tier, None, None)

    d1 = phys_evidence.get("delta_1x_db")
    d2 = phys_evidence.get("delta_2x_db")
    dbb = phys_evidence.get("delta_broadband_db")

    if is_ranked and candidates:
        top = candidates[0]
        top_label = top["label"]
        top_pct = top["probability"] * 100.0
        sec_pct = (candidates[1]["probability"] * 100.0) if len(candidates) > 1 else 0.0
        sens_sorted = sorted(
            [r for r in (delta_rows or []) if r.get("sensitivity_delta_prob") is not None],
            key=lambda r: abs(float(r["sensitivity_delta_prob"])),
            reverse=True,
        )
        top_sens = sens_sorted[0]["label"] if sens_sorted else "1X/2X order pattern"
        if top["mechanism"] == "unbalance":
            why = (
                f"{top_label} leads ({top_pct:.1f}%) on Δ1X={d1:+.1f} dB vs Δ2X={d2:+.1f} dB; "
                f"model probability is most sensitive to {top_sens}."
            )
        elif top["mechanism"] == "misalignment":
            why = (
                f"{top_label} leads ({top_pct:.1f}%) on Δ2X={d2:+.1f} dB vs Δ1X={d1:+.1f} dB; "
                f"model probability is most sensitive to {top_sens}."
            )
        else:
            d3 = phys_evidence.get("delta_3x_db")
            why = (
                f"{top_label} leads ({top_pct:.1f}%) on multi-harmonic elevation (Δ3X={d3 if d3 is not None else 0.0:+.1f} dB, ΔBB={dbb:+.1f} dB); "
                f"model probability is most sensitive to {top_sens}."
            )

        margin_pct = top_pct - sec_pct
        knn_note = f"kNN distance {knn_d:.2f} (limit {knn_t:.2f}). " if (knn_d is not None and knn_t is not None) else ""
        tier_note = "TIER_2X excludes 3X+ looseness signatures. " if tier == TIER_2X else ""
        challenges = (
            f"Candidate margin vs runner-up is {margin_pct:.1f} pts; {knn_note}{tier_note}"
            "Trained on contact accelerometers — confirm physically before maintenance."
        )
    elif status == STATUS_UNKNOWN_FAULT_PATTERN:
        why = (
            f"Classifier abstained cleanly: non-order broadband energy (ΔBB={dbb:+.1f} dB) or kNN distance "
            f"({f'{knn_d:.2f} > {knn_t:.2f}' if knn_d and knn_t else 'OOD'}) lies outside 1X–4X shaft fault training support."
        )
        challenges = "Non-synchronous patterns (bearing spalling, rub, cavitation) require higher-bandwidth or contact confirmation."
    elif status == STATUS_MECHANISM_UNCERTAIN:
        if d1 is not None and max(float(d1), float(d2 or 0.0), float(dbb or 0.0)) < 1.5:
            why = "Abstained because all observable order and broadband shifts sit within ±1.5 dB of the reference baseline."
        else:
            why = (
                f"Abstained on confidence/margin gate (top prob {top_p*100:.0f}% vs {min_p*100:.0f}% min, "
                f"margin {margin*100:.0f}% vs {min_m*100:.0f}% min)."
                if top_p is not None and margin is not None
                else f"Abstained on insufficient separation ({rejection_reason})."
            )
        challenges = "Single-camera line-of-sight or missing orthogonal axes can blur unbalance vs. alignment deltas."
    elif is_within:
        why = "Observed spectrum sits within the machine's healthy statistical baseline envelope."
        challenges = "Routine screening only; verify against post-load changes or higher-frequency bearing checks if noise rises."
    elif is_out:
        why = rejection_reason or "Pre-screening gate withheld ensemble inference (missing baseline or insufficient bandwidth)."
        challenges = "Attach a healthy baseline from this same camera angle or capture higher FPS to enable delta-order ranking."
    else:
        why = rejection_reason or "Physical metrology gate locked AI inference to prevent hallucinated fault labels on invalid footage."
        challenges = "Stabilize camera mount / stationary anchor and re-acquire before interpreting machinery condition."

    return {
        "gates": {
            "physics_gate": physics_gate,
            "envelope_ood_gate": ood_gate,
            "ensemble_gate": ens_gate,
            "tier": tier,
            "knn_distance": knn_d,
            "knn_threshold": knn_t,
            "top_prob": top_p,
            "margin": margin,
            "min_prob": round(min_p, 3),
            "min_margin": round(min_m, 3),
        },
        "sensitivity_method": "baseline_zero_perturbation",
        "delta_rows": delta_rows or [],
        "why_ranked": why,
        "what_challenges": challenges,
    }


def _build_recommended_inspection(
    *,
    status: str,
    physical_evidence: Mapping[str, Any],
    top_candidate: str | None = None,
    rejection_reason: str = "",
) -> str:
    tier = physical_evidence.get("observability_tier")
    d1 = physical_evidence.get("delta_1x_db")
    d2 = physical_evidence.get("delta_2x_db")
    d3 = physical_evidence.get("delta_3x_db")
    d_half = physical_evidence.get("delta_half_orders_db")
    d_bb = physical_evidence.get("delta_broadband_db")
    anchor_status = str(physical_evidence.get("anchor_status", "UNKNOWN"))
    axis_used = str(physical_evidence.get("axis_used", "none"))
    aniso = physical_evidence.get("axis_anisotropy_ratio")

    if status == STATUS_MEASUREMENT_REJECTED:
        return (
            f"Measurement rejected ({anchor_status}): {rejection_reason} "
            "Reposition Anchor ROI onto a stationary rigid structure or improve target texture and lighting before re-running."
        )
    if status == STATUS_OUTSIDE_ENVELOPE:
        return (
            f"Outside ML envelope: {rejection_reason} "
            "Verify nominal shaft RPM, capture >= 2.3X fundamental bandwidth, and link a healthy 3+ run baseline."
        )
    if status == STATUS_WITHIN_BASELINE:
        return (
            "Asset vibration remains within its healthy baseline statistical envelope; no fault intervention needed. "
            "Continue routine optical screening or enable Force Reference Delta Comparison to inspect sub-threshold spectral drift."
        )
    if status == STATUS_UNKNOWN_FAULT_PATTERN:
        bb_str = f"{d_bb:+.1f} dB" if isinstance(d_bb, (int, float)) else "elevated"
        return (
            f"Abstained (unknown fault pattern): broadband/non-synchronous energy ({bb_str}) sits outside the "
            "trained 1X–4X shaft fault manifold. Inspect bearings, lubrication, or rub clearances using a contact accelerometer or ultrasonic probe."
        )
    if status == STATUS_MECHANISM_UNCERTAIN:
        if rejection_reason:
            return (
                f"No fault mechanism ranked: {rejection_reason}. "
                "Vibration amplitudes across observable shaft harmonics and broadband floor sit at or below the reference baseline; "
                "verify sensor/plane placement, operating load, or speed parity before diagnosing a fault."
            )
        d1_s = f"{d1:+.1f} dB" if isinstance(d1, (int, float)) else "--"
        d2_s = f"{d2:+.1f} dB" if isinstance(d2, (int, float)) else "--"
        return (
            f"Spectral signatures overlap without sufficient separation (Δ1X={d1_s}, Δ2X={d2_s}). "
            "Check both rotor balance and coupling alignment concurrently, and capture orthogonal camera axes or >= 3.3X bandwidth for disambiguation."
        )

    # CANDIDATE_MECHANISMS
    tier_note = (
        " Note: TIER_2X bandwidth cannot exclude structural looseness above 2.3X."
        if tier == TIER_2X
        else ""
    )
    aniso_note = (
        f" Orbital anisotropy ratio {aniso:.2f} across {axis_used.upper()} axes."
        if isinstance(aniso, (int, float))
        else ""
    )
    if top_candidate == "unbalance":
        return (
            f"Inspect rotor mass balance, impeller debris buildup, balance weights, and keyway seating "
            f"(Δ1X={d1:+.1f} dB vs Δ2X={d2:+.1f} dB).{aniso_note}{tier_note}"
        )
    if top_candidate == "misalignment":
        return (
            f"Check coupling parallel/angular alignment, housing soft-foot shims, and thermal shaft growth "
            f"(Δ2X={d2:+.1f} dB vs Δ1X={d1:+.1f} dB).{aniso_note}{tier_note}"
        )
    return (
        f"Torque-check foundation anchor bolts, pillow-block housing bolts, and baseplate grout for structural looseness "
        f"(Δ3X={d3 if d3 is not None else 0.0:+.1f} dB, ΔHalf-Orders={d_half if d_half is not None else 0.0:+.1f} dB).{aniso_note}"
    )


def _extract_summary_from_input(
    *,
    summary: OrderBandSummary | Mapping[str, Any] | None,
    freqs: np.ndarray | None,
    psd: np.ndarray | None,
    nominal_rpm: float,
    f_usable_hz: float,
    f_min_hz: float,
) -> OrderBandSummary | None:
    if summary is not None:
        if isinstance(summary, OrderBandSummary):
            return summary
        return order_band_summary_from_dict(summary)
    if freqs is not None and psd is not None:
        f_arr = np.asarray(freqs, dtype=np.float64)
        p_arr = np.asarray(psd, dtype=np.float64)
        if len(f_arr) >= 4 and len(f_arr) == len(p_arr):
            eff_usable = min(float(f_usable_hz), float(f_arr[-1]))
            if eff_usable > f_min_hz:
                return extract_order_band_summary(
                    f_arr,
                    p_arr,
                    nominal_rpm=float(nominal_rpm),
                    f_usable_hz=eff_usable,
                    f_min_hz=float(f_min_hz),
                )
    return None


def _base_physical_evidence(
    *,
    nominal_rpm: float | None,
    f_usable_hz: float | None,
    axis_used: str = "none",
    anchor_status: str = "UNKNOWN",
    tier: str | None = None,
) -> dict[str, Any]:
    return {
        "delta_1x_db": None,
        "delta_2x_db": None,
        "delta_3x_db": None,
        "delta_4x_db": None,
        "delta_sub_db": None,
        "delta_half_orders_db": None,
        "delta_broadband_db": None,
        "delta_2x_minus_1x_db": None,
        "delta_3x_minus_1x_db": None,
        "elevated_harmonic_count": None,
        "prominence_1x_db": None,
        "refined_1x_hz": None,
        "observability_tier": tier,
        "axis_used": axis_used,
        "axis_anisotropy_ratio": None,
        "anchor_status": anchor_status,
        "nominal_rpm": float(nominal_rpm) if nominal_rpm is not None else None,
        "f_usable_hz": float(f_usable_hz) if f_usable_hz is not None else None,
    }


def diagnose_spectrum_pair(
    *,
    freqs: np.ndarray | None,
    psd: np.ndarray | None,
    signal_quality: str | None = "VALID",
    anchor_contaminated: bool = False,
    nominal_rpm: float | None = None,
    f_usable_hz: float | None = None,
    baseline_status: str | None = None,
    baseline_z_scores: Mapping[str, Any] | None = None,
    baseline_freqs: np.ndarray | None = None,
    baseline_psd: np.ndarray | None = None,
    baseline_summary: OrderBandSummary | Mapping[str, Any] | None = None,
    freqs_y: np.ndarray | None = None,
    psd_y: np.ndarray | None = None,
    signal_quality_y: str | None = None,
    anchor_contaminated_y: bool | None = None,
    baseline_freqs_y: np.ndarray | None = None,
    baseline_psd_y: np.ndarray | None = None,
    baseline_summary_y: OrderBandSummary | Mapping[str, Any] | None = None,
    force_evaluate: bool = False,
    run_id: str | None = None,
    reference_source: str | None = None,
    reference_id: str | None = None,
    model_path: Path | str | None = None,
    model_card_path: Path | str | None = None,
    f_min_hz: float = 2.0,
    validity: MeasurementValidity | None = None,
) -> DiagnosticResult:
    """Evaluate baseline-relative fault mechanism hypotheses under hard observability gates."""
    t_start = time.perf_counter()
    z_clean = (
        {str(k): float(v) for k, v in baseline_z_scores.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
        if baseline_z_scores
        else None
    )

    # 0. Hard V2 Metrology Pre-Gate -> MEASUREMENT_REJECTED (never invokes ML model, overrides force_evaluate)
    if validity is not None:
        if validity.validity_state == "REJECTED" or ML_DIAGNOSTICS not in validity.permitted_analyses:
            rej_reasons = list(validity.reasons) or ["Metrology validity gate blocked ML diagnostics."]
            rej_reason = f"Metrology validity gate ({validity.validity_state}): {'; '.join(rej_reasons)}"
            env_fmax = float(validity.frequency_envelope.f_max_hz)
            eff_f_cap = (
                min(float(f_usable_hz), env_fmax)
                if f_usable_hz is not None and math.isfinite(float(f_usable_hz)) and float(f_usable_hz) > 0.0
                else env_fmax
            )
            phys = _base_physical_evidence(
                nominal_rpm=nominal_rpm,
                f_usable_hz=eff_f_cap,
                axis_used="none",
                anchor_status=f"METROLOGY_{validity.validity_state}",
            )
            phys["validity_state"] = validity.validity_state
            phys["validity_reasons"] = rej_reasons
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return DiagnosticResult(
                status=STATUS_MEASUREMENT_REJECTED,
                physical_evidence=phys,
                model_evidence={
                    "model_architecture": "MetrologyPreGate",
                    "model_source": "metrology_pre_gate",
                    "candidate_mechanisms": [],
                    "abstention_label": STATUS_MEASUREMENT_REJECTED,
                    "abstention_reason": rej_reason,
                    "validity_reasons": rej_reasons,
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(None, "metrology_pre_gate"),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_MEASUREMENT_REJECTED,
                    tier=None,
                    phys_evidence=phys,
                    rejection_reason=rej_reason,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_MEASUREMENT_REJECTED,
                physical_evidence=phys,
                rejection_reason=rej_reason,
            ),
                run_id=run_id,
                reference_source=reference_source,
                reference_id=reference_id,
                baseline_status=baseline_status,
                forced_evaluation=force_evaluate,
                baseline_z_scores=z_clean,
            )

        env_fmax = float(validity.frequency_envelope.f_max_hz)
        if f_usable_hz is not None and math.isfinite(float(f_usable_hz)) and float(f_usable_hz) > 0.0:
            f_usable_hz = min(float(f_usable_hz), env_fmax)
        else:
            f_usable_hz = env_fmax

    artifact, _ = load_fault_ranker(model_path, model_card_path)
    model_source = "trained_rbf_svm" if artifact is not None else "physics_rule_fallback"
    model_arch = (
        f"{artifact.get('selected_model', 'RBF-SVM')} (Calibrated)"
        if artifact is not None
        else "PhysicsRuleFallback"
    )

    has_x = freqs is not None and psd is not None and len(freqs) >= 4
    has_y = freqs_y is not None and psd_y is not None and len(freqs_y) >= 4

    x_contam = bool(anchor_contaminated) or signal_quality == "CONTAMINATED"
    x_usable = has_x and signal_quality == "VALID" and not x_contam

    if has_y:
        eff_y_qual = signal_quality_y if signal_quality_y is not None else signal_quality
        eff_y_contam = (
            bool(anchor_contaminated_y)
            if anchor_contaminated_y is not None
            else (bool(anchor_contaminated) if signal_quality_y is None else eff_y_qual == "CONTAMINATED")
        )
        y_usable = eff_y_qual == "VALID" and not eff_y_contam
    else:
        eff_y_qual = None
        eff_y_contam = False
        y_usable = False

    # 1. Optical / Anchor Rejection Gate -> MEASUREMENT_REJECTED
    if not x_usable and not y_usable:
        if x_contam or eff_y_contam:
            anchor_status = "CONTAMINATED"
            rej_reason = "Anchor contamination flagged; camera/reference base motion couples into target measurements."
        else:
            anchor_status = str(signal_quality or "INVALID")
            rej_reason = (
                f"Optical signal quality is '{signal_quality}' with insufficient valid vibration amplitude or correlation."
            )
        phys = _base_physical_evidence(
            nominal_rpm=nominal_rpm,
            f_usable_hz=f_usable_hz,
            axis_used="none",
            anchor_status=anchor_status,
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return DiagnosticResult(
            status=STATUS_MEASUREMENT_REJECTED,
            physical_evidence=phys,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
            "abstention_label": STATUS_MEASUREMENT_REJECTED,
            "abstention_reason": rej_reason,
            "inference_ms": elapsed_ms,
            "knn_distance": None,
            "scope_disclosure": _build_scope_disclosure(None, model_source),
            "evidence_reasoning": _build_evidence_reasoning(
                status=STATUS_MEASUREMENT_REJECTED,
                tier=None,
                phys_evidence=phys,
                rejection_reason=rej_reason,
            ),
        },
        recommended_inspection=_build_recommended_inspection(
            status=STATUS_MEASUREMENT_REJECTED,
            physical_evidence=phys,
            rejection_reason=rej_reason,
        ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    # Determine which valid axis(es) participate in spectral diagnosis
    if x_usable and y_usable:
        anchor_status = "CLEAN"
        axis_used = "xy"
        primary_freqs, primary_psd = np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64)
        sec_freqs, sec_psd = np.asarray(freqs_y, dtype=np.float64), np.asarray(psd_y, dtype=np.float64)
        base_prim_f, base_prim_p, base_prim_s = baseline_freqs, baseline_psd, baseline_summary
        base_sec_f, base_sec_p, base_sec_s = baseline_freqs_y, baseline_psd_y, baseline_summary_y
    elif x_usable:
        anchor_status = (
            f"X CLEAN (Y excluded: {eff_y_qual})" if has_y and eff_y_qual else "CLEAN"
        )
        axis_used = "x"
        primary_freqs, primary_psd = np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64)
        sec_freqs = sec_psd = None
        base_prim_f, base_prim_p, base_prim_s = baseline_freqs, baseline_psd, baseline_summary
        base_sec_f = base_sec_p = base_sec_s = None
    else:
        anchor_status = f"Y CLEAN (X excluded: {'CONTAMINATED' if x_contam else signal_quality})"
        axis_used = "y"
        primary_freqs, primary_psd = np.asarray(freqs_y, dtype=np.float64), np.asarray(psd_y, dtype=np.float64)
        sec_freqs = sec_psd = None
        base_prim_f, base_prim_p, base_prim_s = baseline_freqs_y, baseline_psd_y, baseline_summary_y
        base_sec_f = base_sec_p = base_sec_s = None

    eff_usable = (
        min(float(f_usable_hz), float(primary_freqs[-1]))
        if f_usable_hz is not None and math.isfinite(float(f_usable_hz)) and float(f_usable_hz) > 0.0
        else None
    )

    # 2A. Bandwidth & RPM Envelope Gate -> OUTSIDE_ENVELOPE
    pre_obs = check_ml_observability(
        signal_quality="VALID",
        anchor_contaminated=False,
        nominal_rpm=nominal_rpm,
        f_usable_hz=eff_usable,
        prominence_1x_db=None,
    )
    if not pre_obs.eligible or pre_obs.tier is None:
        phys = _base_physical_evidence(
            nominal_rpm=nominal_rpm,
            f_usable_hz=eff_usable,
            axis_used=axis_used,
            anchor_status=anchor_status,
            tier=pre_obs.tier,
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return DiagnosticResult(
            status=STATUS_OUTSIDE_ENVELOPE,
            physical_evidence=phys,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": STATUS_OUTSIDE_ENVELOPE,
                "abstention_reason": pre_obs.reason,
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(pre_obs.tier, model_source),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_OUTSIDE_ENVELOPE,
                    tier=pre_obs.tier,
                    phys_evidence=phys,
                    rejection_reason=pre_obs.reason,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_OUTSIDE_ENVELOPE,
                physical_evidence=phys,
                rejection_reason=pre_obs.reason,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    tier = pre_obs.tier
    assert eff_usable is not None and nominal_rpm is not None

    # Extract current axis OrderBandSummary and check 1X prominence >= 6.0 dB
    try:
        curr_prim = extract_order_band_summary(
            primary_freqs,
            primary_psd,
            nominal_rpm=float(nominal_rpm),
            f_usable_hz=float(eff_usable),
            f_min_hz=float(f_min_hz),
        )
    except ValueError as exc:
        phys = _base_physical_evidence(
            nominal_rpm=nominal_rpm,
            f_usable_hz=eff_usable,
            axis_used=axis_used,
            anchor_status=anchor_status,
            tier=tier,
        )
        reason = f"Unable to integrate order bands within observable spectrum: {exc}"
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return DiagnosticResult(
            status=STATUS_OUTSIDE_ENVELOPE,
            physical_evidence=phys,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": STATUS_OUTSIDE_ENVELOPE,
                "abstention_reason": reason,
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(tier, model_source),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_OUTSIDE_ENVELOPE,
                    tier=tier,
                    phys_evidence=phys,
                    rejection_reason=reason,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_OUTSIDE_ENVELOPE,
                physical_evidence=phys,
                rejection_reason=reason,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    curr_sec: OrderBandSummary | None = None
    if axis_used == "xy" and sec_freqs is not None and sec_psd is not None:
        try:
            curr_sec = extract_order_band_summary(
                sec_freqs,
                sec_psd,
                nominal_rpm=float(nominal_rpm),
                f_usable_hz=min(float(eff_usable), float(sec_freqs[-1])),
                f_min_hz=float(f_min_hz),
            )
        except ValueError:
            curr_sec = None

    effective_prom_1x = curr_prim.prominence_1x_db
    if curr_sec is not None:
        effective_prom_1x = max(effective_prom_1x, curr_sec.prominence_1x_db)

    prom_obs = check_ml_observability(
        signal_quality="VALID",
        anchor_contaminated=False,
        nominal_rpm=nominal_rpm,
        f_usable_hz=eff_usable,
        prominence_1x_db=effective_prom_1x,
    )
    if not prom_obs.eligible:
        phys = _base_physical_evidence(
            nominal_rpm=nominal_rpm,
            f_usable_hz=eff_usable,
            axis_used=axis_used,
            anchor_status=anchor_status,
            tier=tier,
        )
        phys["prominence_1x_db"] = round(float(effective_prom_1x), 2)
        phys["refined_1x_hz"] = round(float(curr_prim.f1_refined_hz), 3)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return DiagnosticResult(
            status=STATUS_OUTSIDE_ENVELOPE,
            physical_evidence=phys,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": STATUS_OUTSIDE_ENVELOPE,
                "abstention_reason": prom_obs.reason,
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(tier, model_source),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_OUTSIDE_ENVELOPE,
                    tier=tier,
                    phys_evidence=phys,
                    rejection_reason=prom_obs.reason,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_OUTSIDE_ENVELOPE,
                physical_evidence=phys,
                rejection_reason=prom_obs.reason,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    # 2B. Healthy Reference Baseline Requirement Gate -> OUTSIDE_ENVELOPE
    base_prim = _extract_summary_from_input(
        summary=base_prim_s,
        freqs=base_prim_f,
        psd=base_prim_p,
        nominal_rpm=float(nominal_rpm),
        f_usable_hz=float(eff_usable),
        f_min_hz=float(f_min_hz),
    )
    base_sec = _extract_summary_from_input(
        summary=base_sec_s,
        freqs=base_sec_f,
        psd=base_sec_p,
        nominal_rpm=float(nominal_rpm),
        f_usable_hz=float(eff_usable),
        f_min_hz=float(f_min_hz),
    )
    if base_prim is None:
        phys = _base_physical_evidence(
            nominal_rpm=nominal_rpm,
            f_usable_hz=eff_usable,
            axis_used=axis_used,
            anchor_status=anchor_status,
            tier=tier,
        )
        phys["prominence_1x_db"] = round(float(effective_prom_1x), 2)
        phys["refined_1x_hz"] = round(float(curr_prim.f1_refined_hz), 3)
        missing_ref_reason = (
            f"No reference healthy baseline spectrum available for delta ranking. {_EXP2A_CITATION}"
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return DiagnosticResult(
            status=STATUS_OUTSIDE_ENVELOPE,
            physical_evidence=phys,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": STATUS_OUTSIDE_ENVELOPE,
                "abstention_reason": missing_ref_reason,
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(tier, model_source),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_OUTSIDE_ENVELOPE,
                    tier=tier,
                    phys_evidence=phys,
                    rejection_reason=missing_ref_reason,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_OUTSIDE_ENVELOPE,
                physical_evidence=phys,
                rejection_reason=missing_ref_reason,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    use_dual_axes = curr_sec is not None and base_sec is not None
    if not use_dual_axes and axis_used == "xy":
        axis_used = "x"
        anchor_status = "X CLEAN (Y baseline reference unavailable)"

    # Recompute exact features & physical evidence dict
    features = extract_baseline_relative_features(
        curr_prim,
        base_prim,
        tier,
        current_y=curr_sec if use_dual_axes else None,
        baseline_y=base_sec if use_dual_axes else None,
    )

    anisotropy_ratio: float | None = None
    if use_dual_axes and curr_sec is not None:
        e1_p = max(float(curr_prim.band_energies.get("1x", 0.0)), 1e-30)
        e1_s = max(float(curr_sec.band_energies.get("1x", 0.0)), 1e-30)
        anisotropy_ratio = round(
            min(math.sqrt(max(e1_p, e1_s) / min(e1_p, e1_s)), 999.9),
            3,
        )

    phys_evidence: dict[str, Any] = {
        "delta_1x_db": round(float(features["delta_1x_db"]), 3),
        "delta_2x_db": round(float(features["delta_2x_db"]), 3),
        "delta_3x_db": round(float(features["delta_3x_db"]), 3) if "delta_3x_db" in features else None,
        "delta_4x_db": round(float(features["delta_4x_db"]), 3) if "delta_4x_db" in features else None,
        "delta_sub_db": round(float(features["delta_sub_db"]), 3),
        "delta_half_orders_db": round(float(features["delta_half_orders_db"]), 3),
        "delta_broadband_db": round(float(features["delta_broadband_db"]), 3),
        "delta_2x_minus_1x_db": round(float(features["delta_2x_minus_1x_db"]), 3),
        "delta_3x_minus_1x_db": (
            round(float(features["delta_3x_minus_1x_db"]), 3)
            if "delta_3x_minus_1x_db" in features
            else None
        ),
        "elevated_harmonic_count": (
            int(features["elevated_harmonic_count"])
            if "elevated_harmonic_count" in features
            else None
        ),
        "prominence_1x_db": round(float(effective_prom_1x), 2),
        "refined_1x_hz": round(float(curr_prim.f1_refined_hz), 3),
        "observability_tier": tier,
        "axis_used": axis_used,
        "axis_anisotropy_ratio": anisotropy_ratio,
        "anchor_status": anchor_status,
        "nominal_rpm": float(nominal_rpm),
        "f_usable_hz": round(float(eff_usable), 3),
    }

    # 3. Healthy Statistical Baseline Gate -> WITHIN_BASELINE
    norm_status = str(baseline_status).strip().lower() if baseline_status else ""
    if norm_status == "normal" and not force_evaluate:
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return DiagnosticResult(
            status=STATUS_WITHIN_BASELINE,
            physical_evidence=phys_evidence,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": STATUS_WITHIN_BASELINE,
                "abstention_reason": (
                    "Baseline screening status is Normal; fault mechanism classification is suppressed "
                    "unless Force Reference Delta Comparison is enabled."
                ),
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(tier, model_source),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_WITHIN_BASELINE,
                    tier=tier,
                    phys_evidence=phys_evidence,
                    features=features,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_WITHIN_BASELINE,
                physical_evidence=phys_evidence,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    # 3b. Positive Order-Elevation Guardrail (prevents negative/sub-noise extrapolation)
    sync_keys = ["delta_1x_db", "delta_2x_db"]
    elevation_keys = [
        "delta_1x_db",
        "delta_2x_db",
        "delta_half_orders_db",
        "delta_broadband_db",
    ]
    if "delta_3x_db" in features:
        sync_keys.append("delta_3x_db")
        elevation_keys.append("delta_3x_db")
    if "delta_4x_db" in features:
        sync_keys.append("delta_4x_db")
        elevation_keys.append("delta_4x_db")
    max_sync_db = max(float(features[k]) for k in sync_keys)
    max_elevation_db = max(float(features[k]) for k in elevation_keys)
    d_half_val = float(features.get("delta_half_orders_db", 0.0))
    d_bb_val = float(features.get("delta_broadband_db", 0.0))
    no_positive_elevation = (max_elevation_db < 1.5) or (
        max_sync_db < 0.0 and d_bb_val < 4.0 and d_half_val < 6.0
    )
    if no_positive_elevation:
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        if max_elevation_db < 1.5:
            no_elev_reason = (
                "no_positive_order_elevation: maximum observable order/half-order/broadband elevation is "
                f"{max_elevation_db:+.2f} dB (< +1.50 dB above reference baseline)"
            )
            insp_reason = (
                f"no shaft harmonic rose above reference baseline (max Δ={max_elevation_db:+.2f} dB < +1.50 dB)"
            )
        else:
            no_elev_reason = (
                "no_positive_order_elevation: all observable synchronous harmonics sit below baseline "
                f"(max sync Δ={max_sync_db:+.2f} dB < 0.00 dB, ΔBB={d_bb_val:+.2f} dB)"
            )
            insp_reason = (
                f"no synchronous shaft harmonic rose above reference baseline (max sync Δ={max_sync_db:+.2f} dB < 0.00 dB)"
            )
        return DiagnosticResult(
            status=STATUS_MECHANISM_UNCERTAIN,
            physical_evidence=phys_evidence,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": STATUS_MECHANISM_UNCERTAIN,
                "abstention_reason": no_elev_reason,
                "inference_ms": elapsed_ms,
                "knn_distance": None,
                "scope_disclosure": _build_scope_disclosure(tier, model_source),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=STATUS_MECHANISM_UNCERTAIN,
                    tier=tier,
                    phys_evidence=phys_evidence,
                    features=features,
                    rejection_reason=no_elev_reason,
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=STATUS_MECHANISM_UNCERTAIN,
                physical_evidence=phys_evidence,
                rejection_reason=insp_reason,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    # 4. Run Local ML Artifact (or physics rule fallback) & OOD/Margin Gates
    routing_note: str | None = None
    if artifact is not None and tier in artifact["tiers"]:
        prob_map, gate_res, routing_note = _predict_with_artifact(artifact, features, tier)
    else:
        prob_map, gate_res = _predict_with_fallback(features, tier)

    gate_label = str(gate_res["label"])
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    knn_val = (
        round(float(gate_res["knn_distance"]), 3)
        if gate_res.get("knn_distance") is not None
        else None
    )

    if gate_res["abstained"]:
        final_status = (
            STATUS_UNKNOWN_FAULT_PATTERN
            if gate_label == STATUS_UNKNOWN_FAULT_PATTERN
            else STATUS_MECHANISM_UNCERTAIN
        )
        return DiagnosticResult(
            status=final_status,
            physical_evidence=phys_evidence,
            model_evidence={
                "model_architecture": model_arch,
                "model_source": model_source,
                "candidate_mechanisms": [],
                "abstention_label": final_status,
                "abstention_reason": str(gate_res["reason"]),
                "inference_ms": elapsed_ms,
                "knn_distance": knn_val,
                "scope_disclosure": _build_scope_disclosure(tier, model_source, routing_note),
                "evidence_reasoning": _build_evidence_reasoning(
                    status=final_status,
                    tier=tier,
                    phys_evidence=phys_evidence,
                    features=features,
                    gate_res=gate_res,
                    rejection_reason=str(gate_res["reason"]),
                ),
            },
            recommended_inspection=_build_recommended_inspection(
                status=final_status,
                physical_evidence=phys_evidence,
            ),
            run_id=run_id,
            reference_source=reference_source,
            reference_id=reference_id,
            baseline_status=baseline_status,
            forced_evaluation=force_evaluate,
            baseline_z_scores=z_clean,
        )

    ranked = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
    candidates = [
        {
            "mechanism": mech,
            "label": MECHANISM_LABELS.get(mech, mech.replace("_", " ").title()),
            "probability": round(float(prob), 4),
        }
        for mech, prob in ranked
    ]
    top_mech = candidates[0]["mechanism"] if candidates else None
    use_svm_member = "svm_manifold_consensus" in str(gate_res.get("reason", ""))
    e1x_p = float(curr_prim.band_energies.get("1x", 0.0))
    e1x_s = (
        float(curr_sec.band_energies.get("1x", 0.0))
        if (use_dual_axes and curr_sec is not None)
        else 0.0
    )
    elevated_bands = {
        hk: bool(
            float(features.get(f"delta_{hk}_db", 0.0)) >= 6.0
            and (
                float(curr_prim.band_energies.get(hk, 0.0)) >= 0.04 * e1x_p
                or (
                    use_dual_axes
                    and curr_sec is not None
                    and float(curr_sec.band_energies.get(hk, 0.0)) >= 0.04 * e1x_s
                )
            )
        )
        for hk in ("2x", "3x", "4x")
        if f"delta_{hk}_db" in features
    }
    delta_rows = _compute_feature_sensitivity(
        artifact,
        features,
        tier,
        prob_map,
        top_mech,
        use_svm_member=use_svm_member,
        elevated_bands=elevated_bands,
    )
    reasoning = _build_evidence_reasoning(
        status=STATUS_CANDIDATE_MECHANISMS,
        tier=tier,
        phys_evidence=phys_evidence,
        features=features,
        gate_res=gate_res,
        candidates=candidates,
        delta_rows=delta_rows,
    )

    return DiagnosticResult(
        status=STATUS_CANDIDATE_MECHANISMS,
        physical_evidence=phys_evidence,
        model_evidence={
            "model_architecture": model_arch,
            "model_source": model_source,
            "candidate_mechanisms": candidates,
            "abstention_label": "ACCEPTED",
            "abstention_reason": (
                routing_note if routing_note else str(gate_res["reason"])
            ),
            "inference_ms": elapsed_ms,
            "knn_distance": knn_val,
            "scope_disclosure": _build_scope_disclosure(tier, model_source, routing_note),
            "evidence_reasoning": reasoning,
        },
        recommended_inspection=_build_recommended_inspection(
            status=STATUS_CANDIDATE_MECHANISMS,
            physical_evidence=phys_evidence,
            top_candidate=top_mech,
        ),
        run_id=run_id,
        reference_source=reference_source,
        reference_id=reference_id,
        baseline_status=baseline_status,
        forced_evaluation=force_evaluate,
        baseline_z_scores=z_clean,
    )


def build_run_order_band_summary(
    *,
    nominal_rpm: float | None,
    f_usable_hz: float | None,
    freqs_x: np.ndarray | None = None,
    psd_x: np.ndarray | None = None,
    freqs_y: np.ndarray | None = None,
    psd_y: np.ndarray | None = None,
    f_min_hz: float = 2.0,
) -> dict[str, Any] | None:
    """Extract compact JSON-serializable OrderBandSummary dict for persisted runs."""
    if nominal_rpm is None or not math.isfinite(float(nominal_rpm)) or float(nominal_rpm) <= 0.0:
        return None
    if f_usable_hz is None or not math.isfinite(float(f_usable_hz)) or float(f_usable_hz) <= float(f_min_hz):
        return None

    out: dict[str, Any] = {
        "nominal_rpm": float(nominal_rpm),
        "f_usable_hz": float(f_usable_hz),
        "x": None,
        "y": None,
    }
    for key, f_arr, p_arr in (("x", freqs_x, psd_x), ("y", freqs_y, psd_y)):
        if f_arr is not None and p_arr is not None:
            f_np = np.asarray(f_arr, dtype=np.float64)
            p_np = np.asarray(p_arr, dtype=np.float64)
            if len(f_np) >= 4 and len(f_np) == len(p_np):
                eff_u = min(float(f_usable_hz), float(f_np[-1]))
                if eff_u > float(f_min_hz):
                    try:
                        obs_sum = extract_order_band_summary(
                            f_np,
                            p_np,
                            nominal_rpm=float(nominal_rpm),
                            f_usable_hz=eff_u,
                            f_min_hz=float(f_min_hz),
                        )
                        out[key] = order_band_summary_to_dict(obs_sum)
                    except ValueError:
                        out[key] = None
    if out["x"] is None and out["y"] is None:
        return None
    return out

