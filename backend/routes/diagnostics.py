"""Local AI fault-mechanism diagnostic endpoints and optional Ollama triage."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import threading
from typing import Any, Mapping

from fastapi import APIRouter, Depends, HTTPException, status
import cv2
import numpy as np

from backend.deps import get_client_id, get_manager, get_storage
from backend.manager import MonitoringManager
from backend.presets import get_preset, resolve_video_path
from backend.schemas import (
    DiagnosticsCopilotRequest,
    DiagnosticsEvaluateLiveRequest,
    DiagnosticsEvaluateRequest,
    DiagnosticsMagnifyPresetRequest,
    DiagnosticsMagnifyRequest,
    MagnifierRenderRequest,
    sanitize_json,
)
from phasesight.magnifier import QUARANTINE_DISCLOSURE, magnify_video_roi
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
from phasesight.tracker import ROI

router = APIRouter(prefix="/diagnostics", tags=["diagnostics"])
magnifier_router = APIRouter(prefix="/magnifier", tags=["magnifier"])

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


def _resolve_f1_hz_for_magnify(
    nominal_rpm_override: float | None,
    asset_nominal_rpm: float | None,
    summ: Mapping[str, Any],
) -> float | None:
    for rpm_cand in (nominal_rpm_override, asset_nominal_rpm):
        if isinstance(rpm_cand, (int, float)) and math.isfinite(float(rpm_cand)) and float(rpm_cand) > 0:
            return float(rpm_cand) / 60.0
    obs = summ.get("order_band_summary")
    if isinstance(obs, Mapping):
        for axis_k in ("x", "y"):
            sub = obs.get(axis_k)
            if isinstance(sub, Mapping):
                f1 = sub.get("nominal_f1_hz")
                if isinstance(f1, (int, float)) and math.isfinite(float(f1)) and float(f1) > 0:
                    return float(f1)
    for axis_k in ("x_axis", "y_axis"):
        sub = summ.get(axis_k)
        if isinstance(sub, Mapping) and str(sub.get("signal_quality") or "").upper() == "VALID":
            f_dom = sub.get("dominant_frequency_hz")
            if isinstance(f_dom, (int, float)) and math.isfinite(float(f_dom)) and float(f_dom) > 0:
                return float(f_dom)
    return None


def _coerce_roi_from_sources(
    primary: Any,
    fallback: Any = None,
) -> ROI | None:
    for cand in (primary, fallback):
        if cand is None:
            continue
        if isinstance(cand, Mapping):
            try:
                return ROI(
                    x=int(cand["x"]),
                    y=int(cand["y"]),
                    width=int(cand["width"]),
                    height=int(cand["height"]),
                )
            except Exception:
                continue
        elif hasattr(cand, "x") and hasattr(cand, "y") and hasattr(cand, "width") and hasattr(cand, "height"):
            try:
                return ROI(
                    x=int(cand.x),
                    y=int(cand.y),
                    width=int(cand.width),
                    height=int(cand.height),
                )
            except Exception:
                continue
    return None


def _default_upload_target_roi(video_path: Path) -> ROI:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return ROI(x=16, y=16, width=64, height=64)
    try:
        w = max(64, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 320))
        h = max(64, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 240))
    finally:
        cap.release()
    rw = max(48, min(w - 16, w // 2))
    rh = max(48, min(h - 16, h // 2))
    rx = max(4, (w - rw) // 2)
    ry = max(4, (h - rh) // 2)
    return ROI(x=rx, y=ry, width=rw, height=rh)


def _pad_roi_min_size(
    roi: ROI | None,
    video_path: Path,
    min_dim: int = 48,
) -> ROI | None:
    """Expand small AutoMesh ROIs centered on the sensor to satisfy >=32x32 tracker requirement."""
    if roi is None:
        return None
    if roi.width >= min_dim and roi.height >= min_dim:
        return roi
    cap = cv2.VideoCapture(str(video_path))
    w_img, h_img = 1280, 720
    if cap.isOpened():
        try:
            w_img = max(min_dim, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280))
            h_img = max(min_dim, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720))
        finally:
            cap.release()
    new_w = min(w_img, max(min_dim, int(roi.width)))
    new_h = min(h_img, max(min_dim, int(roi.height)))
    cx = float(roi.x) + 0.5 * float(roi.width)
    cy = float(roi.y) + 0.5 * float(roi.height)
    new_x = max(0, min(w_img - new_w, int(round(cx - 0.5 * new_w))))
    new_y = max(0, min(h_img - new_h, int(round(cy - 0.5 * new_h))))
    return ROI(x=new_x, y=new_y, width=new_w, height=new_h)


def _rois_overlap(a: ROI | None, b: ROI | None) -> bool:
    if a is None or b is None:
        return False
    return not (
        a.x + a.width <= b.x
        or b.x + b.width <= a.x
        or a.y + a.height <= b.y
        or b.y + b.height <= a.y
    )


@router.post("/magnify")
async def magnify_saved_run(
    request: DiagnosticsMagnifyRequest,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Generate a quarantined anchor-stabilized animated WebP for V1 inspection or V2 mesh runs."""
    run = storage.get_inspection_run(request.run_id)
    mesh_run = None if run is not None else storage.get_mesh_run(request.run_id, owner_id=client_id)
    if run is None and mesh_run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection run '{request.run_id}' not found.",
        )

    raw_video_path = run.video_path if run is not None else mesh_run.video_path  # type: ignore[union-attr]
    v_path = Path(raw_video_path)
    if not v_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source video file for this run is unavailable on disk (e.g., live stream or ephemeral upload).",
        )

    if run is not None:
        asset = storage.get_asset(run.asset_id)
        summ = run.summary or {}
        target_roi = _coerce_roi_from_sources(
            summ.get("target_roi_xywh"),
            asset.target_roi if asset else None,
        )
        anchor_roi = _coerce_roi_from_sources(
            summ.get("anchor_roi_xywh"),
            asset.anchor_roi if asset else None,
        )
        fps = float(run.measured_fps or summ.get("fps_used") or 0.0)
        npz_rel_path = run.npz_rel_path
        resolved_run_id = run.run_id
    else:
        assert mesh_run is not None
        asset = storage.get_asset(mesh_run.asset_id) if mesh_run.asset_id else None
        summ = mesh_run.summary or {}
        sensor_entries = summ.get("sensors") or []
        target_bboxes: list[tuple[int, int, int, int]] = []
        anchor_bboxes: list[tuple[int, int, int, int]] = []
        for entry in sensor_entries:
            spec = entry.get("spec") if isinstance(entry, Mapping) else None
            if not isinstance(spec, Mapping):
                continue
            bbox = spec.get("bbox_xywh")
            if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
                continue
            bx, by, bw, bh = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            if bw <= 0 or bh <= 0:
                continue
            if spec.get("role") == "STATIC_ANCHOR":
                anchor_bboxes.append((bx, by, bw, bh))
            elif spec.get("role") == "TARGET" and spec.get("dof_mode") != "REJECTED":
                target_bboxes.append((bx, by, bw, bh))
        if target_bboxes:
            min_x = min(b[0] for b in target_bboxes)
            min_y = min(b[1] for b in target_bboxes)
            max_x2 = max(b[0] + b[2] for b in target_bboxes)
            max_y2 = max(b[1] + b[3] for b in target_bboxes)
            target_roi = ROI(
                x=min_x,
                y=min_y,
                width=max(16, max_x2 - min_x),
                height=max(16, max_y2 - min_y),
            )
        else:
            target_roi = _coerce_roi_from_sources(asset.target_roi if asset else None) or _default_upload_target_roi(v_path)
        if anchor_bboxes:
            ax, ay, aw, ah = anchor_bboxes[0]
            cand_anchor = ROI(x=ax, y=ay, width=aw, height=ah)
            anchor_roi = None if _rois_overlap(target_roi, cand_anchor) else cand_anchor
        else:
            anchor_roi = None
        fps = float(summ.get("fps_used") or 0.0)
        npz_rel_path = None
        resolved_run_id = mesh_run.run_id

    if target_roi is None:
        raise HTTPException(
            status_code=422,
            detail="Target ROI coordinates missing for this inspection run.",
        )

    target_roi = _pad_roi_min_size(target_roi, v_path, min_dim=48)
    anchor_roi = _pad_roi_min_size(anchor_roi, v_path, min_dim=48)

    if not math.isfinite(fps) or fps <= 0:
        raise HTTPException(
            status_code=422,
            detail="Measured FPS unavailable for Nyquist verification.",
        )

    target_roi = _pad_roi_min_size(target_roi, v_path, min_dim=48)
    anchor_roi = _pad_roi_min_size(anchor_roi, v_path, min_dim=48)

    if request.target_freq_hz is not None:
        target_freq_hz = float(request.target_freq_hz)
        eff_order = int(request.harmonic_order) if int(request.harmonic_order) > 0 else 0
    else:
        if int(request.harmonic_order) < 1:
            raise HTTPException(
                status_code=422,
                detail="Supply either target_freq_hz or harmonic_order >= 1.",
            )
        f1_hz = _resolve_f1_hz_for_magnify(
            request.nominal_rpm_override,
            asset.nominal_speed_rpm if asset else None,
            summ,
        )
        if (f1_hz is None or f1_hz <= 0) and mesh_run is not None:
            for o in mesh_run.ods_results or []:
                fq = o.get("frequency_hz")
                if isinstance(fq, (int, float)) and math.isfinite(float(fq)) and float(fq) > 0:
                    f1_hz = float(fq)
                    break
        if f1_hz is None or f1_hz <= 0:
            raise HTTPException(
                status_code=422,
                detail="Nominal RPM or valid shaft fundamental frequency (1X) is required before magnifying harmonics.",
            )
        eff_order = int(request.harmonic_order)
        target_freq_hz = float(f1_hz) * eff_order

    if target_freq_hz > 0.43 * fps:
        label = f"{eff_order}X ({target_freq_hz:.2f} Hz)" if eff_order > 0 else f"{target_freq_hz:.2f} Hz"
        raise HTTPException(
            status_code=422,
            detail=(
                f"Cannot magnify {label}: "
                f"exceeds safe Nyquist limit 0.43 × FPS ({0.43 * fps:.2f} Hz)."
            ),
        )

    precomputed_shifts: list[tuple[float, float]] | None = None
    if npz_rel_path and anchor_roi is not None:
        try:
            arrs = storage.load_run_arrays(npz_rel_path)
            if (
                arrs.anchor_dx_px is not None
                and arrs.anchor_dy_px is not None
                and len(arrs.anchor_dx_px) >= 7
                and np.all(np.isfinite(arrs.anchor_dx_px))
                and np.all(np.isfinite(arrs.anchor_dy_px))
            ):
                precomputed_shifts = [(0.0, 0.0)] + [
                    (float(dx), float(dy))
                    for dx, dy in zip(arrs.anchor_dx_px, arrs.anchor_dy_px)
                ]
        except Exception:
            precomputed_shifts = None

    try:
        res = await asyncio.to_thread(
            magnify_video_roi,
            v_path,
            target_roi,
            anchor_roi,
            target_freq_hz=target_freq_hz,
            harmonic_order=eff_order,
            fps_override=fps,
            gain=float(request.gain),
            max_frames=120,
            anchor_shifts=precomputed_shifts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Motion magnification failed: {exc}",
        )

    return sanitize_json(
        {
            "run_id": resolved_run_id,
            "media_data_url": res.media_data_url,
            "mime_type": res.mime_type,
            "target_freq_hz": res.target_freq_hz,
            "harmonic_order": res.harmonic_order,
            "gain": res.gain,
            "frames_rendered": res.frames_rendered,
            "render_ms": res.render_ms,
            "stabilized": res.stabilized,
            "fps_used": fps,
            "quarantine_note": res.quarantine_note or QUARANTINE_DISCLOSURE,
        }
    )


@router.post("/magnify-preset")
async def magnify_curated_preset(
    request: DiagnosticsMagnifyPresetRequest,
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Magnify a curated preset or uploaded video directly at a harmonic order or arbitrary Hz."""
    if not request.preset_id and not request.upload_id:
        raise HTTPException(
            status_code=422,
            detail="Provide preset_id or upload_id for motion magnification.",
        )

    preset = get_preset(request.preset_id) if request.preset_id else None
    if request.preset_id and not preset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown preset_id '{request.preset_id}'.",
        )

    try:
        v_path = resolve_video_path(request.preset_id, request.upload_id, manager.uploads_dir)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset/upload video file unavailable: {exc}",
        ) from exc

    target_roi = _coerce_roi_from_sources(
        request.target_roi,
        preset.get("default_target_roi") if preset else None,
    )
    anchor_roi = _coerce_roi_from_sources(
        request.anchor_roi,
        preset.get("default_anchor_roi") if preset else None,
    )
    if target_roi is None:
        if request.upload_id:
            target_roi = _default_upload_target_roi(v_path)
        else:
            raise HTTPException(
                status_code=422,
                detail="Preset missing default_target_roi.",
            )

    target_roi = _pad_roi_min_size(target_roi, v_path, min_dim=48)
    anchor_roi = _pad_roi_min_size(anchor_roi, v_path, min_dim=48)
    if _rois_overlap(target_roi, anchor_roi):
        anchor_roi = None

    if request.target_freq_hz is not None:
        target_freq_hz = float(request.target_freq_hz)
        eff_order = int(request.harmonic_order) if int(request.harmonic_order) > 0 else 0
    else:
        if int(request.harmonic_order) < 1:
            raise HTTPException(
                status_code=422,
                detail="Supply either target_freq_hz or harmonic_order >= 1.",
            )
        inferred_rpm: float | None = request.nominal_rpm_override
        if inferred_rpm is None and preset and preset.get("recommended_nominal_rpm"):
            inferred_rpm = float(preset["recommended_nominal_rpm"])
        if inferred_rpm is None and request.preset_id:
            if "1000rpm" in request.preset_id:
                inferred_rpm = 1000.0
            elif "2000rpm" in request.preset_id:
                inferred_rpm = 2000.0
            elif "3000rpm" in request.preset_id:
                inferred_rpm = 3000.0
            elif request.preset_id.startswith("portable_"):
                inferred_rpm = 510.0

        if inferred_rpm is None or inferred_rpm <= 0:
            raise HTTPException(
                status_code=422,
                detail="Supply nominal_rpm_override for this preset.",
            )

        eff_order = int(request.harmonic_order)
        target_freq_hz = (float(inferred_rpm) / 60.0) * eff_order

    fps_override = request.fps_override or (preset.get("recommended_fps_override") if preset else None)
    try:
        res = await asyncio.to_thread(
            magnify_video_roi,
            v_path,
            target_roi,
            anchor_roi,
            target_freq_hz=target_freq_hz,
            harmonic_order=eff_order,
            fps_override=float(fps_override) if fps_override else None,
            gain=float(request.gain),
            max_frames=120,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Preset motion magnification failed: {exc}",
        )

    return sanitize_json(
        {
            "preset_id": request.preset_id,
            "upload_id": request.upload_id,
            "media_data_url": res.media_data_url,
            "mime_type": res.mime_type,
            "target_freq_hz": res.target_freq_hz,
            "harmonic_order": res.harmonic_order,
            "gain": res.gain,
            "frames_rendered": res.frames_rendered,
            "render_ms": res.render_ms,
            "stabilized": res.stabilized,
            "quarantine_note": res.quarantine_note or QUARANTINE_DISCLOSURE,
        }
    )


@magnifier_router.post("/render")
async def render_magnifier(
    request: MagnifierRenderRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Unified motion magnification entrypoint supporting direct Hz bands or shaft orders."""
    eff_order = (
        int(request.harmonic_order)
        if request.harmonic_order is not None
        else (int(request.order) if request.order is not None else (0 if request.target_freq_hz is not None else 2))
    )
    if request.run_id:
        return await magnify_saved_run(
            DiagnosticsMagnifyRequest(
                run_id=request.run_id,
                harmonic_order=eff_order,
                target_freq_hz=request.target_freq_hz,
                gain=request.gain,
                nominal_rpm_override=request.nominal_rpm_override,
            ),
            storage=storage,
        )
    return await magnify_curated_preset(
        DiagnosticsMagnifyPresetRequest(
            preset_id=request.preset_id,
            upload_id=request.upload_id,
            harmonic_order=eff_order,
            target_freq_hz=request.target_freq_hz,
            gain=request.gain,
            nominal_rpm_override=request.nominal_rpm_override,
            fps_override=request.fps_override,
            target_roi=request.target_roi,
            anchor_roi=request.anchor_roi,
        ),
        manager=manager,
    )
