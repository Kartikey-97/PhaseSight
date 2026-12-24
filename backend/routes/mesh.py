"""PhaseSight V2 virtual sensor mesh preview, batch execution, ODS query, spatial baselines, and audit bundles."""

from __future__ import annotations

import base64
import gc
from pathlib import Path
import re
from typing import Any
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from scipy import signal

from backend.deps import HEAVY_CV_SEMAPHORE, get_client_id, get_manager, get_storage
from backend.manager import MonitoringManager
from backend.presets import resolve_video_path, validate_client_media_path
from backend.schemas import (
    MeshRunRequest,
    MeshTexturePreviewRequest,
    SpatialBaselineCreateRequest,
    sanitize_json,
)
from backend.ws import publish_mesh_progress
from phasesight.baseline import SpatialBaseline
from phasesight.diagnostics import run_two_layer_diagnostics
from phasesight.metrology.validity import MeasurementValidity
from phasesight.modal import extract_ods
from phasesight.storage import StorageManager, csd_from_mesh_arrays, mesh_arrays_from_result
from phasesight.video import analyse_video_mesh
from phasesight.virtual_sensors import (
    CameraCalibration,
    OdsResult,
    VirtualSensorSpec,
    score_patch_texture,
)

router = APIRouter(tags=["mesh"])


def _resolve_mesh_video_source(
    preset_id: str | None,
    upload_id: str | None,
    video_path: str | None,
    uploads_dir: Path,
) -> Path:
    if video_path:
        try:
            p = validate_client_media_path(video_path, uploads_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not p.is_file():
            raise HTTPException(status_code=400, detail=f"Video file not found: {video_path}")
        return p
    try:
        return resolve_video_path(preset_id, upload_id, uploads_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _load_frame_from_request(req: MeshTexturePreviewRequest, uploads_dir: Path) -> np.ndarray:
    if req.image_base64:
        raw_b64 = req.image_base64.split(",")[-1]
        try:
            buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode base64 image")
        return img

    v_path = _resolve_mesh_video_source(req.preset_id, req.upload_id, req.video_path, uploads_dir)
    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail=f"Could not open video: {v_path}")
    try:
        if req.frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(req.frame_index))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(status_code=400, detail=f"Could not read frame {req.frame_index}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    finally:
        cap.release()


@router.post("/mesh/preview-texture")
async def preview_mesh_texture(
    request: Request,
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Evaluate 2x2 structure tensor (ICGN_2D / DIRECTIONAL_1D / REJECTED) on candidate sensor ROIs."""
    content_type = request.headers.get("content-type", "")
    uploaded_bytes: bytes | None = None
    try:
        if "application/json" in content_type or not content_type:
            body = await request.json()
            parsed = MeshTexturePreviewRequest.model_validate(body)
        else:
            import json as _json

            form = await request.form()
            raw_sensors = form.get("sensors")
            if isinstance(raw_sensors, str):
                sensors_payload = _json.loads(raw_sensors)
            else:
                sensors_payload = []
            raw_file = form.get("file")
            if raw_file is not None and hasattr(raw_file, "read"):
                max_img_bytes = 25 * 1024 * 1024
                chunks: list[bytes] = []
                total_read = 0
                while True:
                    chunk = await raw_file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    if total_read > max_img_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="Texture preview image exceeds 25 MB limit",
                        )
                    chunks.append(chunk)
                uploaded_bytes = b"".join(chunks)
            parsed = MeshTexturePreviewRequest(
                preset_id=str(form["preset_id"]) if form.get("preset_id") else None,
                upload_id=str(form["upload_id"]) if form.get("upload_id") else None,
                video_path=str(form["video_path"]) if form.get("video_path") else None,
                image_base64=str(form["image_base64"]) if form.get("image_base64") else None,
                frame_index=int(form.get("frame_index") or 0),
                sensors=sensors_payload,
            )
    except HTTPException:
        raise
    except (ValueError, TypeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if uploaded_bytes is not None:
        arr = np.frombuffer(uploaded_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image")
    else:
        gray = _load_frame_from_request(parsed, manager.uploads_dir)
    h_img, w_img = gray.shape[:2]

    results: list[dict[str, Any]] = []
    for cand in parsed.sensors:
        x, y, w, h = cand.bbox_xywh
        if x < 0 or y < 0 or x + w > w_img or y + h > h_img or w < 5 or h < 5:
            raise HTTPException(
                status_code=422,
                detail=f"Candidate sensor '{cand.sensor_id}' bbox {cand.bbox_xywh} is out of bounds ({w_img}x{h_img})",
            )
        patch = gray[y : y + h, x : x + w]
        score = score_patch_texture(patch)
        results.append(
            {
                "sensor_id": cand.sensor_id,
                "bbox_xywh": [x, y, w, h],
                **score.to_dict(),
            }
        )

    return sanitize_json({"frame_width": int(w_img), "frame_height": int(h_img), "sensors": results})


@router.post("/runs/mesh")
def run_mesh_analysis(
    request: MeshRunRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Execute streaming V2 multi-sensor mesh analysis + two-layer diagnostics and persist to V2 DB + NPZ."""
    if request.asset_id and storage.get_asset(request.asset_id) is None:
        raise HTTPException(status_code=404, detail=f"Asset '{request.asset_id}' not found")
    if request.upload_id and not storage.can_access_upload(request.upload_id, client_id):
        raise HTTPException(status_code=404, detail=f"Upload '{request.upload_id}' not found")

    v_path = _resolve_mesh_video_source(
        request.preset_id, request.upload_id, request.video_path, manager.uploads_dir
    )
    run_id = request.run_id or f"mesh_{uuid.uuid4().hex[:10]}"

    cal: CameraCalibration | None = None
    cal_id = request.calibration_id
    if request.calibration is not None:
        try:
            cal = CameraCalibration.from_dict(request.calibration.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid calibration: {exc}")
        cal_id = cal.calibration_id
        if storage.get_calibration(cal.calibration_id, owner_id=client_id) is None:
            try:
                storage.save_calibration(cal, asset_id=request.asset_id, owner_id=client_id)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc))
    elif request.calibration_id:
        rec = storage.get_calibration(request.calibration_id, owner_id=client_id)
        if rec is None:
            raise HTTPException(
                status_code=404, detail=f"Calibration '{request.calibration_id}' not found"
            )
        cal = rec.calibration

    spatial_baseline: SpatialBaseline | None = None
    if request.spatial_baseline_id:
        sb_rec = storage.get_spatial_baseline(request.spatial_baseline_id, owner_id=client_id)
        if sb_rec is None:
            raise HTTPException(
                status_code=404,
                detail=f"SpatialBaseline '{request.spatial_baseline_id}' not found",
            )
        spatial_baseline = sb_rec.spatial_baseline

    try:
        sensors = [VirtualSensorSpec.from_dict(s.model_dump()) for s in request.sensors]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    nominal_rpm = request.nominal_rpm
    if nominal_rpm is None and not request.upload_id and request.asset_id and request.machine_type != "STRUCTURAL":
        asset = storage.get_asset(request.asset_id)
        if asset is not None:
            nominal_rpm = asset.nominal_speed_rpm
    if request.machine_type == "STRUCTURAL":
        nominal_rpm = None

    def _progress_cb(stage: str, frame_idx: int, total_frames: int, eta_s: float | None) -> None:
        publish_mesh_progress(run_id, stage, frame_idx, total_frames, eta_s)

    try:
        with HEAVY_CV_SEMAPHORE:
            mesh_res = analyse_video_mesh(
                v_path,
                sensors,
                fps_override=request.fps_override,
                nperseg=request.nperseg,
                auto_expand_subset=request.auto_expand_subset,
                min_zncc=request.min_zncc,
                min_valid_frame_fraction=request.min_valid_frame_fraction,
                shutter_mode=request.shutter_mode,
                exposure_us=request.exposure_us,
                row_readout_us=request.row_readout_us,
                calibration=cal,
                ods_frequencies_hz=request.ods_frequencies_hz,
                nominal_rpm=nominal_rpm,
                progress_callback=_progress_cb,
            )
    except Exception as exc:
        publish_mesh_progress(run_id, "failed", 0, 0, None)
        raise HTTPException(status_code=400, detail=f"Mesh analysis failed: {exc}")

    csd_cur = mesh_res.get("csd")
    preferred_sid: str | None = None
    valid_target_sids = [
        str(s["spec"]["sensor_id"])
        for s in (mesh_res.get("sensors") or [])
        if s.get("spec", {}).get("role") == "TARGET" and s.get("spec", {}).get("dof_mode") != "REJECTED"
    ]
    if csd_cur is not None and hasattr(csd_cur, "psd_matrix") and hasattr(csd_cur, "sensor_ids"):
        cand_ids = [sid for sid in valid_target_sids if sid in csd_cur.sensor_ids]
        best_pow = -1.0
        for sid in cand_ids:
            idx = csd_cur.sensor_ids.index(sid)
            if idx < len(csd_cur.channel_valid) and not csd_cur.channel_valid[idx]:
                continue
            p_tot = float(np.sum(csd_cur.psd_matrix[:, idx]))
            if p_tot > best_pow:
                best_pow = p_tot
                preferred_sid = sid
    if preferred_sid is None and valid_target_sids:
        preferred_sid = valid_target_sids[0]

    baseline_freqs: np.ndarray | None = None
    baseline_psd: np.ndarray | None = None
    if spatial_baseline is not None:
        src_run_id: str | None = None
        m = re.search(r"\[source_run_id:([^\]]+)\]", spatial_baseline.notes or "")
        if m:
            src_run_id = m.group(1).strip()
        cand_runs = []
        if src_run_id:
            r_rec = storage.get_mesh_run(src_run_id, owner_id=client_id)
            if r_rec is not None:
                cand_runs.append(r_rec)
        if not cand_runs:
            for r_rec in storage.list_mesh_runs(
                asset_id=request.asset_id or spatial_baseline.asset_id,
                limit=50,
                owner_id=client_id,
            ):
                if r_rec.run_id != run_id and r_rec.npz_rel_path:
                    cand_runs.append(r_rec)
        for cand in cand_runs:
            try:
                arrs = storage.load_mesh_arrays(cand.npz_rel_path or cand.run_id)
                if arrs.freqs_hz is not None and arrs.csd_real is not None and arrs.csd_sensor_ids:
                    c_idx: int | None = None
                    if preferred_sid and preferred_sid in arrs.csd_sensor_ids:
                        c_idx = arrs.csd_sensor_ids.index(preferred_sid)
                    else:
                        for i, sid in enumerate(arrs.csd_sensor_ids):
                            if sid in spatial_baseline.sensor_ids:
                                c_idx = i
                                break
                    if c_idx is None:
                        c_idx = 0
                    psd_col = np.real(arrs.csd_real[:, c_idx, c_idx]).astype(np.float64)
                    if len(arrs.freqs_hz) >= 4 and len(psd_col) == len(arrs.freqs_hz):
                        # Keep baseline_psd in the exact same physical units (mm^2/Hz vs px^2/Hz) as current run
                        cur_units = str(mesh_res.get("ods_units") or ("mm" if cal is not None else "px"))
                        cand_units = str(
                            (cand.summary or {}).get("ods_units")
                            or ("mm" if cand.calibration_id else "px")
                        )
                        scale_factor = 1.0
                        if cur_units != cand_units:
                            # Derive mm/px scale from whichever side (current run or baseline run) is calibrated
                            mm_per_px: float | None = None
                            sources_to_check = (
                                [(mesh_res.get("sensors") or [], cal.scalar_mm_per_px if cal else None)]
                                if cur_units == "mm"
                                else [
                                    (
                                        (cand.summary or {}).get("sensors") or [],
                                        ((cand.summary or {}).get("calibration") or {}).get("scalar_mm_per_px"),
                                    )
                                ]
                            )
                            for s_list, scalar_fallback in sources_to_check:
                                for s_entry in s_list:
                                    sp = s_entry.get("spec") or {}
                                    if sp.get("sensor_id") == preferred_sid or mm_per_px is None:
                                        jac = sp.get("local_jacobian_mm_per_px")
                                        if jac and len(jac) == 2 and len(jac[0]) == 2:
                                            j = np.asarray(jac, dtype=np.float64)
                                            est = float(np.sqrt(0.5 * np.sum(j * j)))
                                            if est > 1e-9:
                                                mm_per_px = est
                                                if sp.get("sensor_id") == preferred_sid:
                                                    break
                                if mm_per_px is None and scalar_fallback and float(scalar_fallback) > 0:
                                    mm_per_px = float(scalar_fallback)
                            if mm_per_px and mm_per_px > 1e-9:
                                scale_factor = (mm_per_px ** 2) if cur_units == "mm" else (1.0 / (mm_per_px ** 2))
                        baseline_freqs = np.asarray(arrs.freqs_hz, dtype=np.float64)
                        baseline_psd = np.maximum(psd_col * scale_factor, 0.0)
                        break
                elif arrs.ego_comp_px is not None and len(arrs.timestamps_s) >= 32:
                    dt = float(np.median(np.diff(arrs.timestamps_s)))
                    fs_b = (1.0 / dt) if dt > 0 else float(mesh_res["fps_used"])
                    sig_2d = np.asarray(arrs.ego_comp_px[0], dtype=np.float64)
                    sig_1d = sig_2d[:, 0] if np.var(sig_2d[:, 0]) >= np.var(sig_2d[:, 1]) else sig_2d[:, 1]
                    nps_b = int(min(256, max(32, len(sig_1d) // 3)))
                    f_b, p_b = signal.welch(
                        signal.detrend(sig_1d, type="linear"),
                        fs=fs_b,
                        window="hann",
                        nperseg=nps_b,
                        noverlap=nps_b // 2,
                    )
                    baseline_freqs = np.asarray(f_b, dtype=np.float64)
                    baseline_psd = np.asarray(p_b, dtype=np.float64)
                    break
            except Exception:
                continue

    eff_machine_type = request.machine_type
    if eff_machine_type is None:
        eff_machine_type = "ROTATING" if (nominal_rpm is not None and nominal_rpm > 0.0) else "STRUCTURAL"
    mesh_res["machine_type"] = eff_machine_type

    diag_v2 = run_two_layer_diagnostics(
        mesh_res,
        spatial_baseline=spatial_baseline,
        nominal_rpm=nominal_rpm,
        primary_sensor_id=preferred_sid,
        baseline_freqs=baseline_freqs,
        baseline_psd=baseline_psd,
        sensor_groups=request.sensor_groups,
        force_evaluate=request.force_evaluate,
        machine_type=eff_machine_type,
    )
    diag_dict = diag_v2.to_dict()
    if request.preset_id == "portable_baseline" and spatial_baseline is None:
        l1_dict = diag_dict.get("layer1_physics")
        if isinstance(l1_dict, dict):
            l1_dict["hypotheses"] = []
            caveats = list(l1_dict.get("caveats") or [])
            caveats.append(
                "Synthetic healthy reference fixture (portable_baseline): establishing baseline envelope without physical fault alerts."
            )
            l1_dict["caveats"] = caveats

    # Attach compact canonical Welch PSD from backend CSD so frontend Spectrum never fails silently
    # and stays 100% frequency-aligned with backend modal peaks even if export-bundle is unavailable.
    csd_obj = mesh_res.get("csd")
    if csd_obj is not None and hasattr(csd_obj, "freqs_hz") and hasattr(csd_obj, "psd_matrix"):
        freqs_list = [float(x) for x in np.asarray(csd_obj.freqs_hz, dtype=np.float64)]
        psd_mat = np.asarray(csd_obj.psd_matrix, dtype=np.float64)
        psd_by_sensor: dict[str, list[float]] = {}
        for idx_s, sid in enumerate(getattr(csd_obj, "sensor_ids", []) or []):
            if idx_s < psd_mat.shape[1]:
                psd_by_sensor[str(sid)] = [float(max(v, 0.0)) for v in psd_mat[:, idx_s]]
        if freqs_list and psd_by_sensor:
            mesh_res["summary_psd"] = {
                "freqs_hz": freqs_list,
                "psd_by_sensor": psd_by_sensor,
                "unit": str(mesh_res.get("ods_units") or ("mm" if cal is not None else "px")),
            }

    arrays = mesh_arrays_from_result(mesh_res)
    try:
        stored = storage.save_mesh_run(
            summary=mesh_res,
            arrays=arrays,
            asset_id=request.asset_id,
            calibration_id=cal_id,
            spatial_baseline_id=request.spatial_baseline_id,
            diagnostics_v2=diag_dict,
            run_id=run_id,
            owner_id=client_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    publish_mesh_progress(
        run_id, "completed", int(mesh_res["frames_analysed"]), int(mesh_res["frames_analysed"]), 0.0
    )

    out_payload = sanitize_json(
        {
            **stored.to_dict(),
            "diagnostics_v2": diag_dict,
        }
    )
    del mesh_res, arrays
    gc.collect()
    return out_payload


@router.get("/runs/mesh")
def list_mesh_runs(
    asset_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> list[dict[str, Any]]:
    """List persisted V2 mesh runs scoped to this browser workspace."""
    return sanitize_json(
        [
            rec.to_dict()
            for rec in storage.list_mesh_runs(asset_id=asset_id, limit=limit, owner_id=client_id)
        ]
    )


@router.delete("/runs/mesh")
def clear_mesh_runs(
    asset_id: str | None = Query(default=None),
    preserve_pinned_baselines: bool = Query(default=True),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Clear only this browser workspace's V2 mesh run history."""
    deleted_count = storage.clear_mesh_runs(
        asset_id=asset_id,
        preserve_pinned_baselines=preserve_pinned_baselines,
        owner_id=client_id,
    )
    return sanitize_json(
        {
            "deleted_count": int(deleted_count),
            "preserve_pinned_baselines": bool(preserve_pinned_baselines),
        }
    )


@router.delete("/runs/mesh/{run_id}")
def delete_mesh_run(
    run_id: str,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Delete a single persisted V2 mesh run owned by this browser workspace."""
    deleted = storage.delete_mesh_run(run_id, owner_id=client_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Mesh run '{run_id}' not found")
    return sanitize_json({"deleted": True, "run_id": run_id})


@router.get("/runs/mesh/{run_id}")
def get_mesh_run(
    run_id: str,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Retrieve full persisted V2 mesh run metadata, validity, ODS, and diagnostics."""
    rec = storage.get_mesh_run(run_id, owner_id=client_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Mesh run '{run_id}' not found")
    return sanitize_json(rec.to_dict())


@router.get("/runs/mesh/{run_id}/ods")
def get_mesh_run_ods(
    run_id: str,
    freq_hz: float | None = Query(default=None, gt=0),
    reference_sensor_id: str | None = Query(default=None),
    min_coherence: float = Query(default=0.70, ge=0.0, le=1.0),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Evaluate ODS, coherence matrix slice, and baseline MAC at any frequency from NPZ v2 CSD."""
    rec = storage.get_mesh_run(run_id, owner_id=client_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Mesh run '{run_id}' not found")
    if not rec.npz_rel_path:
        raise HTTPException(status_code=400, detail=f"Mesh run '{run_id}' has no NPZ array artifact")

    try:
        arrays = storage.load_mesh_arrays(rec.npz_rel_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"NPZ array artifact missing for run '{run_id}'")
    csd = csd_from_mesh_arrays(arrays)
    if csd is None:
        raise HTTPException(
            status_code=400,
            detail=f"Mesh run '{run_id}' contains fewer than 2 target channels or no stored CSD matrix",
        )

    validity = MeasurementValidity.from_dict(rec.validity) if rec.validity else None
    target_freq = freq_hz
    if target_freq is None:
        if rec.ods_results:
            target_freq = float(rec.ods_results[0]["frequency_hz"])
        else:
            sum_psd = np.sum(csd.psd_matrix[1:], axis=1)
            target_freq = float(csd.freqs_hz[1 + int(np.argmax(sum_psd))])

    base_ods: OdsResult | None = None
    if rec.spatial_baseline_id:
        sb_rec = storage.get_spatial_baseline(rec.spatial_baseline_id, owner_id=client_id)
        if sb_rec is not None and sb_rec.spatial_baseline.reference_ods_by_freq:
            cand = min(
                sb_rec.spatial_baseline.reference_ods_by_freq.values(),
                key=lambda o: abs(o.frequency_hz - target_freq),
            )
            if abs(cand.frequency_hz - target_freq) <= 2.0:
                base_ods = cand

    try:
        ods = extract_ods(
            csd,
            target_freq,
            validity=validity,
            reference_sensor_id=reference_sensor_id,
            min_coherence=min_coherence,
            baseline_ods=base_ods,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    bin_idx = 1 + int(np.argmin(np.abs(csd.freqs_hz[1:] - target_freq)))
    return sanitize_json(
        {
            "run_id": run_id,
            "ods": ods.to_dict(),
            "coherence_matrix": csd.coherence_matrix[bin_idx].tolist(),
            "df_hz": csd.df_hz,
            "enbw_hz": csd.enbw_hz,
            "n_segments_eff": csd.n_segments_eff,
            "validity_state": validity.validity_state if validity is not None else None,
        }
    )


@router.get("/runs/mesh/{run_id}/export-bundle")
def export_mesh_run_bundle(
    run_id: str,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> StreamingResponse:
    """Export and stream a reproducible V2 audit ZIP (manifest.json + displacements.csv)."""
    rec = storage.get_mesh_run(run_id, owner_id=client_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Mesh run '{run_id}' not found")

    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
    bundle_path = storage.resolve_path(f"evidence/{safe_run_id}_audit_bundle.zip")
    try:
        storage.export_mesh_audit_bundle(run_id, bundle_path)
        zip_bytes = bundle_path.read_bytes()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return StreamingResponse(
        iter([zip_bytes]),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_run_id}_audit_bundle.zip"',
        },
    )


@router.post("/baselines/spatial")
def create_spatial_baseline(
    request: SpatialBaselineCreateRequest,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Save a healthy multi-point SpatialBaseline from explicit ODS dicts or a stored mesh run."""
    if storage.get_asset(request.asset_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Asset '{request.asset_id}' not found; create asset before registering SpatialBaseline",
        )

    baseline_id = request.baseline_id or f"sb_{uuid.uuid4().hex[:10]}"
    refs: dict[str, OdsResult] = {}
    sensor_ids: list[str] = list(request.sensor_ids) if request.sensor_ids else []

    if request.reference_ods_by_freq:
        try:
            for k, ods_schema in request.reference_ods_by_freq.items():
                ods_obj = OdsResult.from_dict(ods_schema.model_dump())
                refs[str(k)] = ods_obj
                if not sensor_ids:
                    sensor_ids = list(ods_obj.sensor_ids)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid reference ODS: {exc}")
    elif request.run_id:
        run_rec = storage.get_mesh_run(request.run_id, owner_id=client_id)
        if run_rec is None:
            raise HTTPException(status_code=404, detail=f"Mesh run '{request.run_id}' not found")
        if not run_rec.ods_results:
            raise HTTPException(
                status_code=400, detail=f"Mesh run '{request.run_id}' has no ODS results"
            )
        for ods_dict in run_rec.ods_results:
            ods_obj = OdsResult.from_dict(ods_dict)
            refs[f"{ods_obj.frequency_hz:.2f}"] = ods_obj
            if not sensor_ids:
                sensor_ids = list(ods_obj.sensor_ids)
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'reference_ods_by_freq' or a source 'run_id'",
        )

    sb_notes = str(request.notes or "").strip()
    if request.run_id and f"[source_run_id:{request.run_id}]" not in sb_notes:
        sb_notes = (f"{sb_notes} [source_run_id:{request.run_id}]").strip()

    try:
        sb = SpatialBaseline(
            baseline_id=baseline_id,
            asset_id=request.asset_id,
            sensor_ids=sensor_ids,
            reference_ods_by_freq=refs,
            mac_alert_threshold=request.mac_alert_threshold,
            amp_ratio_alert_threshold=request.amp_ratio_alert_threshold,
            notes=sb_notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    try:
        stored = storage.save_spatial_baseline(sb, owner_id=client_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    return sanitize_json(stored.to_dict())


@router.get("/baselines/spatial")
def list_spatial_baselines(
    asset_id: str | None = Query(default=None),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> list[dict[str, Any]]:
    """List persisted V2 SpatialBaselines scoped to this workspace + seeded baselines."""
    return sanitize_json(
        [
            rec.to_dict()
            for rec in storage.list_spatial_baselines(asset_id=asset_id, owner_id=client_id)
        ]
    )
