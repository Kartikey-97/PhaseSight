"""Local AI fault-mechanism diagnostic endpoints and optional Ollama triage."""

from __future__ import annotations

import asyncio
import math
import threading
from typing import Any, Mapping

from fastapi import APIRouter, Depends, HTTPException, status
import numpy as np

from backend.deps import get_manager, get_storage
from backend.manager import MonitoringManager
from backend.schemas import (
    DiagnosticsCopilotRequest,
    DiagnosticsEvaluateLiveRequest,
    DiagnosticsEvaluateRequest,
    sanitize_json,
)
from phasesight.ml import (
    OrderBandSummary,
    STATUS_OUTSIDE_ENVELOPE,
    aggregate_order_band_summaries,
    ask_ollama_copilot,
    diagnose_spectrum_pair,
    extract_order_band_summary,
    get_model_card_info,
    order_band_summary_from_dict,
)
from phasesight.storage import InspectionRunRecord, StorageManager, StoredBaseline

router = APIRouter(prefix="/diagnostics", tags=["diagnostics"])

_BASELINE_CACHE_LOCK = threading.Lock()
_BASELINE_ORDER_CACHE: dict[
    tuple[str, str, float, float], tuple[OrderBandSummary | None, OrderBandSummary | None]
] = {}


def _extract_z_scores(assessment: Mapping[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(assessment, Mapping):
        return None
    out: dict[str, float] = {}
    raw_z = assessment.get("z_scores")
    if isinstance(raw_z, Mapping):
        for k, v in raw_z.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                out[str(k)] = float(v)
    deviations = assessment.get("deviations")
    if isinstance(deviations, Mapping):
        for k, dev in deviations.items():
            if isinstance(dev, Mapping):
                zv = dev.get("z_robust")
                if isinstance(zv, (int, float)) and math.isfinite(float(zv)):
                    out[str(k)] = float(zv)
    return out or None


def _run_usable_hz(run: InspectionRunRecord, default_freqs: np.ndarray | None = None) -> float | None:
    summ = run.summary or {}
    x_ax = summ.get("x_axis") or {}
    y_ax = summ.get("y_axis") or {}
    for cand in (
        x_ax.get("usable_max_hz"),
        y_ax.get("usable_max_hz"),
        summ.get("usable_max_hz"),
    ):
        if isinstance(cand, (int, float)) and math.isfinite(float(cand)) and float(cand) > 0:
            return float(cand)
    fps = float(run.measured_fps or summ.get("fps_used") or 0.0)
    if fps > 0.0:
        return 0.45 * fps
    if default_freqs is not None and len(default_freqs) >= 2:
        return float(default_freqs[-1])
    return None


def _load_run_spectra(
    storage: StorageManager,
    run: InspectionRunRecord,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if not run.npz_rel_path:
        return None, None, None, None
    try:
        arrs = storage.load_run_arrays(run.npz_rel_path)
    except Exception:
        return None, None, None, None
    return (
        arrs.x_frequencies_hz,
        arrs.x_psd_px2_per_hz,
        arrs.y_frequencies_hz,
        arrs.y_psd_px2_per_hz,
    )


def _extract_order_pair_for_run(
    storage: StorageManager,
    run: InspectionRunRecord,
    nominal_rpm: float,
    f_usable_hz: float,
) -> tuple[OrderBandSummary | None, OrderBandSummary | None]:
    cached = (run.summary or {}).get("order_band_summary")
    if isinstance(cached, Mapping):
        cached_rpm = cached.get("nominal_rpm")
        cached_u = cached.get("f_usable_hz")
        if (
            isinstance(cached_rpm, (int, float))
            and abs(float(cached_rpm) - float(nominal_rpm)) <= 1e-3
            and isinstance(cached_u, (int, float))
            and abs(float(cached_u) - float(f_usable_hz)) <= 0.5
        ):
            xs = order_band_summary_from_dict(cached["x"]) if isinstance(cached.get("x"), Mapping) else None
            ys = order_band_summary_from_dict(cached["y"]) if isinstance(cached.get("y"), Mapping) else None
            if xs is not None or ys is not None:
                return xs, ys

    fx, px, fy, py = _load_run_spectra(storage, run)
    summ = run.summary or {}
    x_qual = (summ.get("x_axis") or {}).get("signal_quality", "VALID")
    y_qual = (summ.get("y_axis") or {}).get("signal_quality", "VALID")

    xs: OrderBandSummary | None = None
    ys: OrderBandSummary | None = None
    if fx is not None and px is not None and len(fx) >= 4 and x_qual == "VALID":
        eff_u = min(float(f_usable_hz), float(fx[-1]))
        if eff_u > 2.0:
            try:
                xs = extract_order_band_summary(fx, px, nominal_rpm=float(nominal_rpm), f_usable_hz=eff_u)
            except ValueError:
                xs = None
    if fy is not None and py is not None and len(fy) >= 4 and y_qual == "VALID":
        eff_u = min(float(f_usable_hz), float(fy[-1]))
        if eff_u > 2.0:
            try:
                ys = extract_order_band_summary(fy, py, nominal_rpm=float(nominal_rpm), f_usable_hz=eff_u)
            except ValueError:
                ys = None
    return xs, ys


def _resolve_baseline_order_pair(
    storage: StorageManager,
    stored_baseline: StoredBaseline,
    nominal_rpm: float | None,
    f_usable_hz: float | None,
) -> tuple[OrderBandSummary | None, OrderBandSummary | None]:
    if nominal_rpm is None or f_usable_hz is None or nominal_rpm <= 0.0 or f_usable_hz <= 2.0:
        return None, None

    cache_key = (
        str(getattr(storage, "db_path", id(storage))),
        stored_baseline.baseline_id,
        round(float(nominal_rpm), 3),
        round(float(f_usable_hz), 2),
    )
    with _BASELINE_CACHE_LOCK:
        cached = _BASELINE_ORDER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Check persisted summary in StoredBaseline if nominal_rpm & usable band match cleanly
    persisted = (stored_baseline.camera_settings or {}).get("ml_baseline_order_summary")
    if isinstance(persisted, Mapping) and abs(float(persisted.get("nominal_rpm", -1.0)) - float(nominal_rpm)) <= 1e-3:
        px_raw = persisted.get("x")
        py_raw = persisted.get("y")
        px_sum = order_band_summary_from_dict(px_raw) if isinstance(px_raw, Mapping) else None
        py_sum = order_band_summary_from_dict(py_raw) if isinstance(py_raw, Mapping) else None
        ref_u = px_sum.f_usable_hz if px_sum is not None else (py_sum.f_usable_hz if py_sum is not None else 0.0)
        if (px_sum is not None or py_sum is not None) and abs(ref_u - float(f_usable_hz)) <= 0.5:
            res = (px_sum, py_sum)
            with _BASELINE_CACHE_LOCK:
                _BASELINE_ORDER_CACHE[cache_key] = res
            return res

    # Aggregate median baseline OrderBandSummary across baseline member runs
    x_sums: list[OrderBandSummary] = []
    y_sums: list[OrderBandSummary] = []
    for rid in stored_baseline.baseline_record.baseline_run_ids:
        member = storage.get_inspection_run(rid)
        if member is None:
            continue
        xs, ys = _extract_order_pair_for_run(storage, member, float(nominal_rpm), float(f_usable_hz))
        if xs is not None:
            x_sums.append(xs)
        if ys is not None:
            y_sums.append(ys)

    agg_x = aggregate_order_band_summaries(x_sums) if x_sums else None
    agg_y = aggregate_order_band_summaries(y_sums) if y_sums else None
    res = (agg_x, agg_y)
    if agg_x is not None or agg_y is not None:
        with _BASELINE_CACHE_LOCK:
            _BASELINE_ORDER_CACHE[cache_key] = res
    return res


def _resolve_reference_for_asset(
    storage: StorageManager,
    *,
    asset_id: str | None,
    baseline_run_id: str | None,
    nominal_rpm: float | None,
    f_usable_hz: float | None,
) -> dict[str, Any]:
    """Resolve either an explicit reference run or the asset's active healthy baseline."""
    if baseline_run_id:
        ref_run = storage.get_inspection_run(baseline_run_id)
        if not ref_run:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Reference baseline run '{baseline_run_id}' not found.",
            )
        rfx, rpx, rfy, rpy = _load_run_spectra(storage, ref_run)
        ref_summ = ref_run.summary or {}
        ref_xq = (ref_summ.get("x_axis") or {}).get("signal_quality", "VALID")
        ref_yq = (ref_summ.get("y_axis") or {}).get("signal_quality", "VALID")
        base_sx = None
        base_sy = None
        if rfx is None and rfy is None and nominal_rpm and f_usable_hz:
            base_sx, base_sy = _extract_order_pair_for_run(storage, ref_run, float(nominal_rpm), float(f_usable_hz))
        return {
            "reference_source": "reference_run",
            "reference_id": baseline_run_id,
            "baseline_freqs": rfx if ref_xq == "VALID" else None,
            "baseline_psd": rpx if ref_xq == "VALID" else None,
            "baseline_summary": base_sx,
            "baseline_freqs_y": rfy if ref_yq == "VALID" else None,
            "baseline_psd_y": rpy if ref_yq == "VALID" else None,
            "baseline_summary_y": base_sy,
            "has_baseline_link": True,
        }

    if asset_id:
        stored_b = storage.get_latest_baseline_for_asset(asset_id)
        if stored_b:
            bx, by = _resolve_baseline_order_pair(storage, stored_b, nominal_rpm, f_usable_hz)
            return {
                "reference_source": "asset_baseline",
                "reference_id": stored_b.baseline_id,
                "baseline_freqs": None,
                "baseline_psd": None,
                "baseline_summary": bx,
                "baseline_freqs_y": None,
                "baseline_psd_y": None,
                "baseline_summary_y": by,
                "has_baseline_link": True,
            }

    return {
        "reference_source": None,
        "reference_id": None,
        "baseline_freqs": None,
        "baseline_psd": None,
        "baseline_summary": None,
        "baseline_freqs_y": None,
        "baseline_psd_y": None,
        "baseline_summary_y": None,
        "has_baseline_link": False,
    }


@router.get("/model-card")
def get_diagnostics_model_card() -> dict[str, Any]:
    """Return exported ML model card benchmarks and local runtime artifact availability."""
    return sanitize_json(get_model_card_info())


@router.post("/evaluate")
def evaluate_saved_run(
    request: DiagnosticsEvaluateRequest,
    storage: StorageManager = Depends(get_storage),
) -> dict[str, Any]:
    """Evaluate baseline-relative fault mechanisms for a persisted inspection run."""
    run = storage.get_inspection_run(request.run_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection run '{request.run_id}' not found.",
        )

    asset = storage.get_asset(run.asset_id)
    nominal_rpm = (
        float(request.nominal_rpm_override)
        if request.nominal_rpm_override is not None
        else (asset.nominal_speed_rpm if asset else None)
    )

    fx, px, fy, py = _load_run_spectra(storage, run)
    f_usable_hz = _run_usable_hz(run, default_freqs=fx if fx is not None else fy)
    summ = run.summary or {}
    x_ax = summ.get("x_axis") or {}
    y_ax = summ.get("y_axis") or {}

    x_quality = str(x_ax.get("signal_quality") or "INVALID")
    y_quality = str(y_ax.get("signal_quality")) if y_ax else None
    x_contam = x_quality == "CONTAMINATED"
    y_contam = (y_quality == "CONTAMINATED") if y_quality is not None else None

    assessment = summ.get("baseline_assessment")
    baseline_status = None
    if not request.baseline_run_id:
        if isinstance(assessment, Mapping):
            baseline_status = str(
                assessment.get("overall_status") or assessment.get("status") or run.status
            )
        elif run.baseline_id:
            baseline_status = run.status

    ref = _resolve_reference_for_asset(
        storage,
        asset_id=run.asset_id,
        baseline_run_id=request.baseline_run_id,
        nominal_rpm=nominal_rpm,
        f_usable_hz=f_usable_hz,
    )

    result = diagnose_spectrum_pair(
        freqs=fx,
        psd=px,
        signal_quality=x_quality,
        anchor_contaminated=x_contam,
        freqs_y=fy,
        psd_y=py,
        signal_quality_y=y_quality,
        anchor_contaminated_y=y_contam,
        nominal_rpm=nominal_rpm,
        f_usable_hz=f_usable_hz,
        baseline_status=baseline_status,
        baseline_z_scores=_extract_z_scores(assessment),
        baseline_freqs=ref["baseline_freqs"],
        baseline_psd=ref["baseline_psd"],
        baseline_summary=ref["baseline_summary"],
        baseline_freqs_y=ref["baseline_freqs_y"],
        baseline_psd_y=ref["baseline_psd_y"],
        baseline_summary_y=ref["baseline_summary_y"],
        force_evaluate=bool(request.force_evaluate or request.baseline_run_id is not None),
        run_id=run.run_id,
        reference_source=ref["reference_source"],
        reference_id=ref["reference_id"],
    )
    return sanitize_json(result.to_dict())


@router.post("/evaluate-live")
def evaluate_live_session(
    request: DiagnosticsEvaluateLiveRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Evaluate active MonitoringSession rolling Welch PSD against baseline in < 5 ms."""
    session = manager.get_session(request.session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active monitoring session '{request.session_id}' not found.",
        )

    asset = storage.get_asset(session.config.asset_id) if session.config.asset_id else None
    nominal_rpm = (
        float(request.nominal_rpm_override)
        if request.nominal_rpm_override is not None
        else (asset.nominal_speed_rpm if asset else None)
    )

    telemetry = session.get_rolling_telemetry(force=False)
    freqs_list = (telemetry or {}).get("frequencies_hz") or []
    if (
        telemetry is None
        or telemetry.get("state") in ("CREATED", "BUFFERING", "WARMING_UP")
        or len(freqs_list) < 4
    ):
        card_info = get_model_card_info()
        return sanitize_json(
            {
                "status": STATUS_OUTSIDE_ENVELOPE,
                "physical_evidence": {
                    "observability_tier": None,
                    "axis_used": "none",
                    "anchor_status": "WARMING_UP",
                    "nominal_rpm": nominal_rpm,
                    "f_usable_hz": telemetry.get("usable_max_hz") if telemetry else None,
                },
                "model_evidence": {
                    "model_architecture": (
                        f"{card_info.get('selected_model', 'RBF-SVM')} (Calibrated)"
                        if card_info.get("artifact_loaded")
                        else "PhysicsRuleFallback"
                    ),
                    "model_source": card_info.get("model_source"),
                    "candidate_mechanisms": [],
                    "abstention_label": STATUS_OUTSIDE_ENVELOPE,
                    "abstention_reason": (
                        f"Live telemetry state '{(telemetry or {}).get('state', 'CREATED')}' is warming up before full FFT spectral evaluation."
                    ),
                    "inference_ms": 0.1,
                    "knn_distance": None,
                    "scope_disclosure": "Awaiting sufficient rolling samples to populate Welch PSD window.",
                },
                "recommended_inspection": "Hold until rolling FFT buffer completes warmup.",
                "run_id": None,
                "reference_source": None,
                "reference_id": None,
                "baseline_status": None,
                "forced_evaluation": request.force_evaluate,
                "baseline_z_scores": None,
            }
        )

    freqs = np.asarray(freqs_list, dtype=np.float64)
    x_psd = np.asarray(telemetry.get("x_psd") or [], dtype=np.float64)
    y_psd = np.asarray(telemetry.get("y_psd") or [], dtype=np.float64)
    x_ax = telemetry.get("x_axis") or {}
    y_ax = telemetry.get("y_axis") or {}

    f_usable_hz = telemetry.get("usable_max_hz")
    if not isinstance(f_usable_hz, (int, float)) or float(f_usable_hz) <= 0.0:
        fps = float(telemetry.get("measured_fps") or session.config.expected_fps or 30.0)
        f_usable_hz = 0.45 * fps

    x_quality = str(x_ax.get("signal_quality") or "INVALID")
    y_quality = str(y_ax.get("signal_quality")) if y_ax else None
    assessment = telemetry.get("baseline_assessment")
    baseline_status = None
    if not request.baseline_run_id and isinstance(assessment, Mapping):
        baseline_status = str(assessment.get("status") or assessment.get("overall_status") or "")

    ref = _resolve_reference_for_asset(
        storage,
        asset_id=session.config.asset_id,
        baseline_run_id=request.baseline_run_id,
        nominal_rpm=nominal_rpm,
        f_usable_hz=float(f_usable_hz),
    )

    result = diagnose_spectrum_pair(
        freqs=freqs,
        psd=x_psd if len(x_psd) == len(freqs) else None,
        signal_quality=x_quality,
        anchor_contaminated=(x_quality == "CONTAMINATED"),
        freqs_y=freqs if len(y_psd) == len(freqs) else None,
        psd_y=y_psd if len(y_psd) == len(freqs) else None,
        signal_quality_y=y_quality,
        anchor_contaminated_y=(y_quality == "CONTAMINATED") if y_quality is not None else None,
        nominal_rpm=nominal_rpm,
        f_usable_hz=float(f_usable_hz),
        baseline_status=baseline_status or None,
        baseline_z_scores=_extract_z_scores(assessment),
        baseline_freqs=ref["baseline_freqs"],
        baseline_psd=ref["baseline_psd"],
        baseline_summary=ref["baseline_summary"],
        baseline_freqs_y=ref["baseline_freqs_y"],
        baseline_psd_y=ref["baseline_psd_y"],
        baseline_summary_y=ref["baseline_summary_y"],
        force_evaluate=bool(request.force_evaluate or request.baseline_run_id is not None),
        reference_source=ref["reference_source"],
        reference_id=ref["reference_id"],
    )
    return sanitize_json(result.to_dict())


@router.post("/copilot")
async def query_ollama_copilot(request: DiagnosticsCopilotRequest) -> dict[str, Any]:
    """Format an optional local Ollama Q&A triage answer grounded in DiagnosticResult JSON."""
    payload = await asyncio.to_thread(
        ask_ollama_copilot,
        request.diagnostic_result,
        request.question,
        model=request.model,
    )
    return sanitize_json(payload)
