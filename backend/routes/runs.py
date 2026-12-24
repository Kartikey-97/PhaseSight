"""Batch video inspection run endpoints."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from starlette.datastructures import UploadFile

from backend.deps import get_manager, get_storage
from backend.manager import MonitoringManager
from backend.presets import resolve_video_path
from backend.routes.diagnostics import evaluate_saved_run
from backend.routes.videos import stream_upload_to_path
from backend.schemas import (
    AnalyzeDemoPresetRequest,
    DiagnosticsEvaluateRequest,
    ScaleCalibration,
    sanitize_json,
)
from phasesight.analysis import analyse_displacement, compute_calibrated_axis_metrics
from phasesight.baseline import build_baseline, evaluate_run_against_baseline
from phasesight.ml import (
    aggregate_order_band_summaries,
    build_run_order_band_summary,
    extract_order_band_summary,
    order_band_summary_to_dict,
)
from phasesight.storage import AssetRecord, RunArrays, StorageManager
from phasesight.tracker import ROI
from phasesight.video import analyse_video

router = APIRouter(prefix="/runs", tags=["runs"])


def _parse_roi_input(raw: Any, name: str) -> ROI:
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except Exception as exc:
            raise ValueError(f"Invalid JSON for {name}: {exc}")
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError(f"Missing or invalid {name}")

    for k in ("x", "y", "width", "height"):
        if k not in data:
            raise ValueError(f"{name} missing required key '{k}'")

    return ROI(
        x=int(data["x"]),
        y=int(data["y"]),
        width=int(data["width"]),
        height=int(data["height"]),
    )


def _execute_analysis(
    video_path: Path,
    target_roi: ROI,
    anchor_roi: ROI,
    output_dir: Path,
    fps_override: float | None,
    nperseg: int,
) -> tuple[dict[str, Any], RunArrays]:
    """Execute analyse_video and assemble RunArrays."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = analyse_video(
        video_path=video_path,
        target_roi=target_roi,
        anchor_roi=anchor_roi,
        output_dir=output_dir,
        fps_override=fps_override,
        nperseg=nperseg,
    )

    csv_path = Path(summary["outputs"]["csv"])
    timestamps, tgt_dx, tgt_dy, anc_dx, anc_dy, rel_dx, rel_dy = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    tgt_resp, anc_resp = [], []

    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            timestamps.append(float(row["timestamp_s"]))
            tgt_dx.append(float(row["target_dx_px"]))
            tgt_dy.append(float(row["target_dy_px"]))
            anc_dx.append(float(row["anchor_dx_px"]))
            anc_dy.append(float(row["anchor_dy_px"]))
            rel_dx.append(float(row["relative_dx_px"]))
            rel_dy.append(float(row["relative_dy_px"]))
            tgt_resp.append(float(row["target_response"]))
            anc_resp.append(float(row["anchor_response"]))

    t_arr = np.asarray(timestamps, dtype=np.float64)
    x_arr = np.asarray(rel_dx, dtype=np.float64)
    y_arr = np.asarray(rel_dy, dtype=np.float64)

    fs = float(summary.get("fps_used", 30.0))
    nyquist = fs / 2.0
    usable_max = min(nyquist * 0.9, nyquist * 0.95)

    x_res = analyse_displacement(
        t_arr, x_arr, min_frequency_hz=0.5, max_frequency_hz=usable_max, nperseg=nperseg
    )
    y_res = analyse_displacement(
        t_arr, y_arr, min_frequency_hz=0.5, max_frequency_hz=usable_max, nperseg=nperseg
    )

    arrays = RunArrays(
        timestamps_s=t_arr,
        relative_dx_px=x_arr,
        relative_dy_px=y_arr,
        target_dx_px=np.asarray(tgt_dx, dtype=np.float64),
        target_dy_px=np.asarray(tgt_dy, dtype=np.float64),
        anchor_dx_px=np.asarray(anc_dx, dtype=np.float64),
        anchor_dy_px=np.asarray(anc_dy, dtype=np.float64),
        target_response=np.asarray(tgt_resp, dtype=np.float64),
        anchor_response=np.asarray(anc_resp, dtype=np.float64),
        x_frequencies_hz=x_res.frequencies_hz,
        x_psd_px2_per_hz=x_res.psd_px2_per_hz,
        y_frequencies_hz=y_res.frequencies_hz,
        y_psd_px2_per_hz=y_res.psd_px2_per_hz,
    )
    return summary, arrays


def _score_and_persist_run(
    *,
    storage: StorageManager,
    summary: dict[str, Any],
    arrays: RunArrays,
    resolved_path: Path,
    run_id: str,
    effective_asset_id: str,
    existing_asset: AssetRecord,
    explicit_scale_calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply scale calibration, evaluate statistical baseline, attach order bands, and persist run."""
    resolved_scale_calibration = (
        explicit_scale_calibration
        if explicit_scale_calibration is not None
        else existing_asset.scale_calibration
    )
    summary["scale_calibration"] = resolved_scale_calibration
    for axis_key in ("x_axis", "y_axis"):
        axis_summary = summary.get(axis_key)
        if isinstance(axis_summary, dict):
            axis_summary.update(
                compute_calibrated_axis_metrics(
                    rms_displacement_px=float(
                        axis_summary.get("rms_displacement_px", 0.0)
                    ),
                    dominant_frequency_hz=axis_summary.get("dominant_frequency_hz"),
                    signal_quality=str(axis_summary.get("signal_quality", "INVALID")),
                    scale_calibration=resolved_scale_calibration,
                )
            )

    baseline_assessment = None
    stored_b = storage.get_latest_baseline_for_asset(effective_asset_id)
    run_status = "Unassessed"
    if stored_b:
        try:
            eval_axis = "both"
            curr_x_valid = summary.get("x_axis", {}).get("signal_quality") == "VALID"
            curr_y_valid = summary.get("y_axis", {}).get("signal_quality") == "VALID"
            if curr_x_valid and not curr_y_valid:
                eval_axis = "x"
            elif curr_y_valid and not curr_x_valid:
                eval_axis = "y"

            eval_res = evaluate_run_against_baseline(
                summary, stored_b.baseline_record, axis=eval_axis
            )
            eval_dict = eval_res.to_dict()
            eval_dict["overall_status"] = eval_res.status
            dev_zs = [
                abs(v.z_robust)
                for v in eval_res.deviations.values()
                if v.z_robust is not None
            ]
            eval_dict["max_z_score"] = max(dev_zs) if dev_zs else 0.0
            baseline_assessment = eval_dict
            run_status = eval_res.status
        except Exception:
            pass

    obs_summary = build_run_order_band_summary(
        nominal_rpm=existing_asset.nominal_speed_rpm if existing_asset else None,
        f_usable_hz=0.45 * float(summary.get("fps_used", 30.0)),
        freqs_x=arrays.x_frequencies_hz,
        psd_x=arrays.x_psd_px2_per_hz,
        freqs_y=arrays.y_frequencies_hz,
        psd_y=arrays.y_psd_px2_per_hz,
    )
    if obs_summary is not None:
        summary["order_band_summary"] = obs_summary

    run_rec = storage.create_inspection_run(
        asset_id=effective_asset_id,
        video_path=str(resolved_path),
        measured_fps=float(summary.get("fps_used", 30.0)),
        duration_s=float(summary.get("duration_s", 0.0)),
        frames_analysed=int(summary.get("frames_analysed", 0)),
        summary=summary,
        baseline_id=stored_b.baseline_id if stored_b else None,
        arrays=arrays,
        valid_patch_ratio=float(summary.get("valid_patch_ratio", 1.0)),
        status=run_status,
        run_id=run_id,
    )

    return sanitize_json(
        {
            "run_id": run_rec.run_id,
            "asset_id": run_rec.asset_id,
            "measured_fps": float(summary.get("fps_used", 30.0)),
            "duration_s": float(summary.get("duration_s", 0.0)),
            "frames_analysed": int(summary.get("frames_analysed", 0)),
            "x_metrics": summary.get("x_axis"),
            "y_metrics": summary.get("y_axis"),
            "scale_calibration": resolved_scale_calibration,
            "temporal_stability": summary.get("temporal_stability"),
            "summary": summary,
            "baseline_assessment": baseline_assessment,
            "arrays": {
                "timestamps_s": arrays.timestamps_s,
                "times_s": arrays.timestamps_s,
                "relative_dx_px": arrays.relative_dx_px,
                "rel_dx_px": arrays.relative_dx_px,
                "relative_dy_px": arrays.relative_dy_px,
                "rel_dy_px": arrays.relative_dy_px,
                "x_frequencies_hz": arrays.x_frequencies_hz,
                "x_psd_px2_per_hz": arrays.x_psd_px2_per_hz,
                "y_frequencies_hz": arrays.y_frequencies_hz,
                "y_psd_px2_per_hz": arrays.y_psd_px2_per_hz,
            },
        }
    )


@router.post("/analyze")
async def analyze_video_run(
    request: Request,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Run batch offline vibration analysis on a video."""
    content_type = request.headers.get("content-type", "")

    file_obj: UploadFile | None = None
    preset_id: str | None = None
    upload_id: str | None = None
    raw_target_roi: Any = None
    raw_anchor_roi: Any = None
    fps_override: float | None = None
    asset_id: str | None = None
    raw_scale_calibration: Any = None
    nperseg = 256

    if "multipart/form-data" in content_type:
        form = await request.form()
        preset_id = form.get("preset_id")  # type: ignore
        upload_id = form.get("upload_id")  # type: ignore
        raw_target_roi = form.get("target_roi")
        raw_anchor_roi = form.get("anchor_roi")
        fps_override_val = form.get("fps_override")
        if fps_override_val:
            fps_override = float(fps_override_val)  # type: ignore
        asset_id = form.get("asset_id")  # type: ignore
        raw_scale_calibration = form.get("scale_calibration")
        nperseg_val = form.get("nperseg")
        if nperseg_val:
            nperseg = int(nperseg_val)  # type: ignore

        if "file" in form and isinstance(form["file"], UploadFile):
            file_obj = form["file"]
    else:
        body = await request.json()
        preset_id = body.get("preset_id")
        upload_id = body.get("upload_id")
        raw_target_roi = body.get("target_roi")
        raw_anchor_roi = body.get("anchor_roi")
        fps_override = (
            float(body["fps_override"]) if body.get("fps_override") is not None else None
        )
        asset_id = body.get("asset_id")
        raw_scale_calibration = body.get("scale_calibration")
        nperseg = int(body.get("nperseg", 256))

    explicit_scale_calibration: dict[str, Any] | None = None
    if raw_scale_calibration not in (None, "", "null"):
        try:
            parsed_scale = (
                json.loads(raw_scale_calibration)
                if isinstance(raw_scale_calibration, str)
                else raw_scale_calibration
            )
            if parsed_scale is not None:
                explicit_scale_calibration = ScaleCalibration.model_validate(
                    parsed_scale
                ).model_dump()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid scale_calibration: {exc}",
            )

    if file_obj is not None and file_obj.filename:
        upload_id = f"upl_{uuid.uuid4().hex[:10]}"
        ext = Path(file_obj.filename).suffix or ".mp4"
        dest_path = manager.uploads_dir / f"{upload_id}{ext}"
        await stream_upload_to_path(file_obj, dest_path)
        resolved_path = dest_path
        preset_id = None
    else:
        try:
            resolved_path = resolve_video_path(
                preset_id, upload_id, manager.uploads_dir
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            )

    try:
        target_roi = _parse_roi_input(raw_target_roi, "target_roi")
        anchor_roi = _parse_roi_input(raw_anchor_roi, "anchor_roi")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        )

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    output_dir = storage.storage_root / "batch_outputs" / run_id

    try:
        summary, arrays = await asyncio.to_thread(
            _execute_analysis,
            resolved_path,
            target_roi,
            anchor_roi,
            output_dir,
            fps_override,
            nperseg,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Video analysis failed: {exc}",
        )

    effective_asset_id = asset_id or "quick_bench"
    existing_asset = storage.get_asset(effective_asset_id)
    if not existing_asset:
        existing_asset = storage.create_asset(
            name="Quick Bench Asset"
            if effective_asset_id == "quick_bench"
            else effective_asset_id,
            target_roi=target_roi,
            anchor_roi=anchor_roi,
            expected_fps=float(summary.get("fps_used", 30.0)),
            description="Auto-generated default asset for batch analysis runs.",
            asset_id=effective_asset_id,
        )

    return _score_and_persist_run(
        storage=storage,
        summary=summary,
        arrays=arrays,
        resolved_path=resolved_path,
        run_id=run_id,
        effective_asset_id=effective_asset_id,
        existing_asset=existing_asset,
        explicit_scale_calibration=explicit_scale_calibration,
    )


_DEMO_PRESET_SPECS: dict[str, dict[str, Any]] = {
    "misalignment_fault": {
        "asset_id": "demo_misalignment_rig",
        "asset_name": "Demo Portable Rotor Rig (510 RPM)",
        "description": "Guided demo asset (60 FPS portable test rig, 8.5 Hz fundamental).",
        "nominal_rpm": 510.0,
        "expected_fps": 60.0,
        "fps_override": None,
        "target_roi": ROI(360, 110, 160, 160),
        "anchor_roi": ROI(60, 100, 160, 160),
        "ref_video": Path("data/portable/baseline.mp4"),
        "target_video": Path("data/portable/changed.mp4"),
        "fallback_target_video": None,
        "require_valid_axes": ["x"],
        "force_evaluate": False,
        "recommended_harmonic_order": 2,
    },
    "camera_shake_refusal": {
        "asset_id": "demo_misalignment_rig",
        "asset_name": "Demo Portable Rotor Rig (510 RPM)",
        "description": "Guided demo asset (60 FPS portable test rig, 8.5 Hz fundamental).",
        "nominal_rpm": 510.0,
        "expected_fps": 60.0,
        "fps_override": None,
        "target_roi": ROI(360, 110, 160, 160),
        "anchor_roi": ROI(60, 100, 160, 160),
        "ref_video": Path("data/portable/baseline.mp4"),
        "target_video": Path("data/portable/camera_only.mp4"),
        "fallback_target_video": None,
        "require_valid_axes": ["x"],
        "force_evaluate": False,
        "recommended_harmonic_order": 1,
    },
    "industrial_rotor_1000": {
        "asset_id": "demo_industrial_rotor_1000",
        "asset_name": "Kang 500 FPS Industrial Rotor (1000 RPM)",
        "description": "Optional local 500 FPS industrial testbed (1000 RPM, 16.67 Hz fundamental).",
        "nominal_rpm": 1000.0,
        "expected_fps": 500.0,
        "fps_override": 500.0,
        "target_roi": ROI(850, 460, 64, 64),
        "anchor_roi": ROI(600, 560, 64, 64),
        "ref_video": Path("data/rotor_dataset/Raw videos/1000rpm-Unb1.avi"),
        "target_video": Path("data/rotor_dataset/Raw videos/1000rpm-Unb3.avi"),
        "fallback_target_video": Path("data/rotor_dataset/Raw videos/1000rpm-Unb1.avi"),
        "require_valid_axes": ["x"],
        "force_evaluate": True,
        "recommended_harmonic_order": 1,
    },
}


@router.post("/analyze-demo-preset")
async def analyze_demo_preset(
    request: AnalyzeDemoPresetRequest,
    storage: StorageManager = Depends(get_storage),
) -> dict[str, Any]:
    """One-click guided demo workflow: ensures demo asset & baseline, tracks video, and evaluates ML diagnostics."""
    spec = _DEMO_PRESET_SPECS[request.preset_id]
    ref_path: Path = spec["ref_video"]
    target_path: Path = spec["target_video"]
    if not target_path.is_file() and spec["fallback_target_video"] is not None:
        target_path = spec["fallback_target_video"]

    if not ref_path.is_file() or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Local video asset for demo '{request.preset_id}' is not installed "
                f"({ref_path} / {target_path})."
            ),
        )

    asset_id: str = spec["asset_id"]
    nominal_rpm: float = float(spec["nominal_rpm"])
    target_roi: ROI = spec["target_roi"]
    anchor_roi: ROI = spec["anchor_roi"]
    fps_override: float | None = spec["fps_override"]

    asset = storage.get_asset(asset_id)
    if not asset:
        asset = storage.create_asset(
            name=spec["asset_name"],
            target_roi=target_roi,
            anchor_roi=anchor_roi,
            expected_fps=float(spec["expected_fps"]),
            description=spec["description"],
            nominal_speed_rpm=nominal_rpm,
            asset_id=asset_id,
        )

    stored_b = storage.get_latest_baseline_for_asset(asset_id)
    if not stored_b:
        base_run_id = f"run_base_{uuid.uuid4().hex[:8]}"
        base_dir = storage.storage_root / "batch_outputs" / base_run_id
        base_summary, base_arrays = await asyncio.to_thread(
            _execute_analysis,
            ref_path,
            target_roi,
            anchor_roi,
            base_dir,
            fps_override,
            256,
        )
        base_obs = build_run_order_band_summary(
            nominal_rpm=nominal_rpm,
            f_usable_hz=0.45 * float(base_summary.get("fps_used", spec["expected_fps"])),
            freqs_x=base_arrays.x_frequencies_hz,
            psd_x=base_arrays.x_psd_px2_per_hz,
            freqs_y=base_arrays.y_frequencies_hz,
            psd_y=base_arrays.y_psd_px2_per_hz,
        )
        if base_obs is not None:
            base_summary["order_band_summary"] = base_obs

        storage.create_inspection_run(
            asset_id=asset_id,
            video_path=str(ref_path),
            measured_fps=float(base_summary.get("fps_used", spec["expected_fps"])),
            duration_s=float(base_summary.get("duration_s", 0.0)),
            frames_analysed=int(base_summary.get("frames_analysed", 0)),
            summary=base_summary,
            baseline_id=None,
            arrays=base_arrays,
            valid_patch_ratio=float(base_summary.get("valid_patch_ratio", 1.0)),
            status="Normal",
            run_id=base_run_id,
        )

        base_record = build_baseline(
            runs=[dict(base_summary), dict(base_summary), dict(base_summary)],
            asset_id=asset_id,
            require_valid_axes=spec["require_valid_axes"],
            notes=f"Auto-provisioned healthy reference baseline from {ref_path.name}.",
        )
        camera_settings: dict[str, Any] = {}
        f_u = 0.45 * float(base_summary.get("fps_used", spec["expected_fps"]))
        x_sum = (
            extract_order_band_summary(
                base_arrays.x_frequencies_hz,
                base_arrays.x_psd_px2_per_hz,
                nominal_rpm=nominal_rpm,
                f_usable_hz=min(f_u, float(base_arrays.x_frequencies_hz[-1])),
            )
            if base_arrays.x_frequencies_hz is not None
            and base_arrays.x_psd_px2_per_hz is not None
            and (base_summary.get("x_axis") or {}).get("signal_quality") == "VALID"
            else None
        )
        y_sum = (
            extract_order_band_summary(
                base_arrays.y_frequencies_hz,
                base_arrays.y_psd_px2_per_hz,
                nominal_rpm=nominal_rpm,
                f_usable_hz=min(f_u, float(base_arrays.y_frequencies_hz[-1])),
            )
            if base_arrays.y_frequencies_hz is not None
            and base_arrays.y_psd_px2_per_hz is not None
            and (base_summary.get("y_axis") or {}).get("signal_quality") == "VALID"
            else None
        )
        if x_sum is not None or y_sum is not None:
            camera_settings["ml_baseline_order_summary"] = {
                "nominal_rpm": nominal_rpm,
                "x": order_band_summary_to_dict(x_sum) if x_sum is not None else None,
                "y": order_band_summary_to_dict(y_sum) if y_sum is not None else None,
            }
        storage.create_baseline(
            asset_id=asset_id,
            baseline_record=base_record,
            camera_settings=camera_settings,
            notes=f"Auto-provisioned demo baseline ({ref_path.name}).",
        )

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    output_dir = storage.storage_root / "batch_outputs" / run_id
    summary, arrays = await asyncio.to_thread(
        _execute_analysis,
        target_path,
        target_roi,
        anchor_roi,
        output_dir,
        fps_override,
        256,
    )

    payload = _score_and_persist_run(
        storage=storage,
        summary=summary,
        arrays=arrays,
        resolved_path=target_path,
        run_id=run_id,
        effective_asset_id=asset_id,
        existing_asset=asset,
        explicit_scale_calibration=None,
    )

    diag_payload = await asyncio.to_thread(
        evaluate_saved_run,
        DiagnosticsEvaluateRequest(
            run_id=payload["run_id"],
            force_evaluate=bool(spec["force_evaluate"]),
        ),
        storage,
    )
    payload["diagnostic"] = diag_payload
    payload["demo_preset_id"] = request.preset_id
    payload["recommended_harmonic_order"] = spec["recommended_harmonic_order"]
    payload["asset"] = sanitize_json(asset.to_dict())
    return payload


def _serialize_run_record(run_rec: Any) -> dict[str, Any]:
    """Serialize an inspection run record with flattened summary fields for frontend tables."""
    d = run_rec.to_dict()
    summ = d.get("summary") or {}
    x_ax = summ.get("x_axis") or {}
    y_ax = summ.get("y_axis") or {}

    # Determine execution mode
    mode = "LIVE" if summ.get("session_mode") == "continuous_monitoring" else "BATCH"

    d["mode"] = mode
    d["source_type"] = summ.get("source_type") or ("video_file" if mode == "BATCH" else "browser_webcam")
    d["fps"] = float(d.get("measured_fps") or summ.get("fps_used") or 30.0)
    d["x_frequency_hz"] = x_ax.get("dominant_frequency_hz")
    d["y_frequency_hz"] = y_ax.get("dominant_frequency_hz")
    d["x_dominant_frequency_hz"] = x_ax.get("dominant_frequency_hz")
    d["y_dominant_frequency_hz"] = y_ax.get("dominant_frequency_hz")
    d["x_rms_px"] = x_ax.get("rms_displacement_px")
    d["y_rms_px"] = y_ax.get("rms_displacement_px")
    d["x_signal_quality"] = x_ax.get("signal_quality")
    d["y_signal_quality"] = y_ax.get("signal_quality")
    d["scale_calibration"] = summ.get("scale_calibration")
    return sanitize_json(d)


@router.get("")
def list_runs(
    asset_id: str | None = None,
    status: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    storage: StorageManager = Depends(get_storage),
) -> list[dict[str, Any]]:
    """List inspection runs with filtering."""
    runs = storage.list_inspection_runs(
        asset_id=asset_id, limit=limit, offset=offset
    )
    if status is not None:
        runs = [r for r in runs if r.status == status]
    return [_serialize_run_record(r) for r in runs]


@router.get("/{run_id}")
def get_run(
    run_id: str, storage: StorageManager = Depends(get_storage)
) -> dict[str, Any]:
    """Fetch run metadata, summary, review events, and numerical arrays."""
    run = storage.get_inspection_run(run_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run '{run_id}' not found.",
        )

    arrays_dict = None
    if run.npz_rel_path:
        try:
            arrs = storage.load_run_arrays(run.npz_rel_path)
            arrays_dict = {
                "timestamps_s": arrs.timestamps_s,
                "times_s": arrs.timestamps_s,
                "relative_dx_px": arrs.relative_dx_px,
                "rel_dx_px": arrs.relative_dx_px,
                "relative_dy_px": arrs.relative_dy_px,
                "rel_dy_px": arrs.relative_dy_px,
                "target_dx_px": arrs.target_dx_px,
                "target_dy_px": arrs.target_dy_px,
                "anchor_dx_px": arrs.anchor_dx_px,
                "anchor_dy_px": arrs.anchor_dy_px,
                "x_frequencies_hz": arrs.x_frequencies_hz,
                "x_psd_px2_per_hz": arrs.x_psd_px2_per_hz,
                "y_frequencies_hz": arrs.y_frequencies_hz,
                "y_psd_px2_per_hz": arrs.y_psd_px2_per_hz,
            }
        except Exception:
            pass

    reviews = storage.list_review_events_for_run(run_id)
    result = _serialize_run_record(run)
    result["review_events"] = [r.to_dict() for r in reviews]
    result["arrays"] = arrays_dict
    if run.summary:
        result["x_metrics"] = run.summary.get("x_axis")
        result["y_metrics"] = run.summary.get("y_axis")
        if arrays_dict and result["x_metrics"] and "x_frequencies_hz" in arrays_dict:
            result["x_metrics"]["frequencies"] = arrays_dict.get("x_frequencies_hz")
            result["x_metrics"]["psd"] = arrays_dict.get("x_psd_px2_per_hz")
        if arrays_dict and result["y_metrics"] and "y_frequencies_hz" in arrays_dict:
            result["y_metrics"]["frequencies"] = arrays_dict.get("y_frequencies_hz")
            result["y_metrics"]["psd"] = arrays_dict.get("y_psd_px2_per_hz")
    return sanitize_json(result)
