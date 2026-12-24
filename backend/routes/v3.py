"""PhaseSight V3 API endpoints: AutoMesh, VibeField, Transient STFT/Campbell, and Disturbance Lab."""

from __future__ import annotations

import base64
from collections import OrderedDict
import gc
from pathlib import Path
import threading
from typing import Any, Literal
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request

from backend.deps import HEAVY_CV_SEMAPHORE, get_client_id, get_manager, get_storage
from backend.manager import MonitoringManager
from backend.presets import CURATED_PRESETS
from backend.routes.mesh import _resolve_mesh_video_source
from backend.schemas import (
    AutoMeshProposeRequest,
    CameraCalibrationSchema,
    DisturbanceLabRunRequest,
    TransientAnalyzeRequest,
    TransientOdsSliceRequest,
    VibeFieldRequest,
    sanitize_json,
)
from phasesight.metrology.disturbance_lab import (
    DisturbanceConfig,
    run_disturbance_experiment,
    run_disturbance_sweep,
)
from phasesight.metrology.validity import MeasurementValidity
from phasesight.modal import (
    build_campbell_analysis,
    compute_multipoint_stft,
    compute_vibefield,
    extract_ods,
    extract_transient_ods_at_time,
    project_target_displacements,
)
from phasesight.storage import StorageManager, csd_from_mesh_arrays
from phasesight.video import analyse_video_mesh
from phasesight.virtual_sensors import (
    CameraCalibration,
    OdsResult,
    VirtualSensorSpec,
    propose_virtual_sensor_mesh,
)

router = APIRouter(tags=["v3"])

_TRANSIENT_CACHE_MAX = 4
_TRANSIENT_CACHE_LOCK = threading.Lock()


def _get_transient_entry(
    request: Request, entry_id: str, *, owner_id: str | None = None
) -> dict[str, Any] | None:
    with _TRANSIENT_CACHE_LOCK:
        cache = getattr(request.app.state, "v3_transient_cache", None)
        if cache is None:
            return None
        entry = cache.get(entry_id)
        if entry is None:
            return None
        rec_owner = entry.get("owner_id")
        if owner_id is not None and rec_owner is not None and rec_owner != owner_id:
            return None
        cache.move_to_end(entry_id)
        return entry


def _cache_transient_entry(request: Request, entry_id: str, payload: dict[str, Any]) -> None:
    with _TRANSIENT_CACHE_LOCK:
        cache = getattr(request.app.state, "v3_transient_cache", None)
        if cache is None:
            cache = OrderedDict()
            request.app.state.v3_transient_cache = cache
        cache[entry_id] = payload
        cache.move_to_end(entry_id)
        while len(cache) > _TRANSIENT_CACHE_MAX:
            cache.popitem(last=False)


def _resolve_calibration(
    calibration_id: str | None,
    calibration_schema: CameraCalibrationSchema | None,
    storage: StorageManager,
    *,
    owner_id: str | None = None,
) -> CameraCalibration | None:
    if calibration_schema is not None:
        try:
            return CameraCalibration.from_dict(calibration_schema.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid calibration: {exc}")
    if calibration_id:
        rec = storage.get_calibration(calibration_id, owner_id=owner_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Calibration '{calibration_id}' not found")
        return rec.calibration
    return None


def _load_preview_frames(req: AutoMeshProposeRequest, uploads_dir: Path) -> list[np.ndarray]:
    if req.image_base64:
        raw_b64 = req.image_base64.split(",")[-1]
        try:
            buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode base64 image")
        return [img]

    v_path = _resolve_mesh_video_source(req.preset_id, req.upload_id, req.video_path, uploads_dir)
    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail=f"Could not open video: {v_path}")
    try:
        if req.frame_start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(req.frame_start))
        frames: list[np.ndarray] = []
        for _ in range(int(req.preview_frames)):
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY) if frm.ndim == 3 else frm
            frames.append(np.ascontiguousarray(gray, dtype=np.uint8))
            del frm
        if not frames:
            raise HTTPException(
                status_code=400, detail=f"Could not read preview frames starting at {req.frame_start}"
            )
        return frames
    finally:
        cap.release()


def _extract_positions_and_dims(rec: Any) -> tuple[dict[str, tuple[float, float]], int, int]:
    pos_map: dict[str, tuple[float, float]] = {}
    for entry in (rec.summary.get("sensors") or []):
        spec = entry.get("spec", entry)
        sid = spec.get("sensor_id")
        center = spec.get("ref_center_px")
        if sid and center is not None and len(center) >= 2:
            pos_map[str(sid)] = (float(center[0]), float(center[1]))
    acq = rec.summary.get("acquisition_metadata") or {}
    fw = int(acq.get("width") or 1280)
    fh = int(acq.get("height") or 720)
    return pos_map, fw, fh


@router.post("/automesh/propose")
def propose_automesh_route(
    request: AutoMeshProposeRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Propose adaptive 21/31/45 virtual targets and confirmation-gated anchors from texture/CRLB/burst RMS."""
    if request.upload_id and not storage.can_access_upload(request.upload_id, client_id):
        raise HTTPException(status_code=404, detail=f"Upload '{request.upload_id}' not found")
    frames_gray = _load_preview_frames(request, manager.uploads_dir)
    target_y_band: tuple[float, float] | None = None
    target_x_bands: tuple[tuple[float, float], ...] | None = None
    radial_axis: tuple[float, float] | None = None
    anchor_y_exclude: tuple[float, float] | None = None
    eff_max_targets = request.max_targets
    eff_max_anchors = request.max_anchors
    eff_min_spacing = request.min_spacing_px
    if request.preset_id == "ladisk_plate_2d" and frames_gray:
        # Keep 2D structural plate targets strictly inside the speckled plate interior
        # (avoiding perimeter ArUco fiducials and dark frame edges) and well-spread for convex-hull ODS
        target_y_band = (0.19, 0.81)
        target_x_bands = ((0.19, 0.81),)
        eff_max_targets = max(int(request.max_targets), 9)
        eff_max_anchors = 0
        if eff_min_spacing is None:
            eff_min_spacing = max(44, int(round(min(frames_gray[0].shape[0], frames_gray[0].shape[1]) * 0.15)))
    elif request.preset_id and request.preset_id.startswith("rotor_") and frames_gray:
        pmeta = CURATED_PRESETS.get(request.preset_id)
        if pmeta:
            h_f, w_f = int(frames_gray[0].shape[0]), int(frames_gray[0].shape[1])
            roi = (
                pmeta.get("fallback_default_target_roi")
                if w_f < 1000 and pmeta.get("fallback_default_target_roi")
                else pmeta.get("default_target_roi")
            )
            if request.preset_id == "rotor_4s_unb1":
                # 4s-Unb1 shaft centerline sits around y/H ≈ 0.506
                cy_norm = 0.506
                anchor_y_exclude = (0.38, 0.59)
            elif request.preset_id in ("rotor_1000rpm_unb1", "rotor_2000rpm_unb1", "rotor_3000rpm_unb1"):
                # Keep anchors strictly on lower static bench pedestals/base (avoid upper disc & probe stands)
                cy_norm = (
                    (float(roi["y"]) + 0.5 * float(roi["height"])) / float(h_f)
                    if roi and h_f > 0
                    else 0.610
                )
                anchor_y_exclude = (0.05, 0.84)
            elif roi and h_f > 0:
                cy_norm = (float(roi["y"]) + 0.5 * float(roi["height"])) / float(h_f)
                anchor_y_exclude = (max(0.0, cy_norm - 0.14), min(1.0, cy_norm + 0.14))
            else:
                cy_norm = 0.610
                anchor_y_exclude = (0.45, 0.72)
            target_y_band = (max(0.0, cy_norm - 0.042), min(1.0, cy_norm + 0.042))
            # Keep targets strictly on straight shaft spans (exclude flywheel disc, coupling seam & bench clamps)
            target_x_bands = ((0.23, 0.49), (0.53, 0.65), (0.78, 0.88))
            radial_axis = (0.0, 1.0)
    try:
        with HEAVY_CV_SEMAPHORE:
            proposal = propose_virtual_sensor_mesh(
                frames_gray,
                max_targets=eff_max_targets,
                max_anchors=eff_max_anchors,
                min_spacing_px=eff_min_spacing,
                candidate_subset_sizes=request.candidate_subset_sizes,
                sigma_intensity=request.sigma_intensity,
                crlb_target_px=request.crlb_target_px,
                asset_id=request.asset_id,
                preview_frame_limit=request.preview_frames,
                motion_threshold_px=request.motion_threshold_px,
                target_y_range_norm=target_y_band,
                target_x_ranges_norm=target_x_bands,
                force_radial_axis=radial_axis,
                anchor_y_exclude_range_norm=anchor_y_exclude,
            )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    out_payload = sanitize_json(proposal.to_dict())
    del frames_gray, proposal
    gc.collect()
    return out_payload


@router.post("/runs/mesh/{run_id}/vibefield")
def compute_run_vibefield(
    run_id: str,
    request: VibeFieldRequest | None = Body(default=None),
    freq_hz: float | None = Query(default=None, gt=0),
    grid_width: int = Query(default=96, ge=8, le=256),
    grid_height: int = Query(default=64, ge=8, le=256),
    baseline_run_id: str | None = Query(default=None),
    reference_sensor_id: str | None = Query(default=None),
    min_coherence: float = Query(default=0.70, ge=0.0, le=1.0),
    interpolation_method: Literal["linear", "cubic"] = Query(default="linear"),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Compute bounded Convex-Hull VibeField complex ODS surface and LONO CV error for a stored run."""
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

    eff_freq = request.freq_hz if (request and request.freq_hz is not None) else freq_hz
    eff_gw = request.grid_width if request is not None else grid_width
    eff_gh = request.grid_height if request is not None else grid_height
    eff_base_id = (
        request.baseline_run_id if (request and request.baseline_run_id is not None) else baseline_run_id
    )
    eff_ref = (
        request.reference_sensor_id
        if (request and request.reference_sensor_id is not None)
        else reference_sensor_id
    )
    eff_coh = request.min_coherence if request is not None else min_coherence
    eff_method = request.interpolation_method if request is not None else interpolation_method

    if eff_freq is None:
        if rec.ods_results:
            eff_freq = float(rec.ods_results[0]["frequency_hz"])
        else:
            sum_psd = np.sum(csd.psd_matrix[1:], axis=1)
            eff_freq = float(csd.freqs_hz[1 + int(np.argmax(sum_psd))])

    validity = MeasurementValidity.from_dict(rec.validity) if rec.validity else None
    base_ods: OdsResult | None = None
    if eff_base_id:
        base_rec = storage.get_mesh_run(eff_base_id, owner_id=client_id)
        if base_rec is None:
            raise HTTPException(status_code=404, detail=f"Baseline mesh run '{eff_base_id}' not found")
        if base_rec.npz_rel_path:
            try:
                base_arrays = storage.load_mesh_arrays(base_rec.npz_rel_path)
            except FileNotFoundError:
                base_arrays = None
            base_csd = csd_from_mesh_arrays(base_arrays) if base_arrays is not None else None
            if base_csd is not None:
                base_val = MeasurementValidity.from_dict(base_rec.validity) if base_rec.validity else None
                try:
                    base_ods = extract_ods(
                        base_csd,
                        eff_freq,
                        validity=base_val,
                        reference_sensor_id=eff_ref,
                        min_coherence=eff_coh,
                    )
                except ValueError:
                    base_ods = None
    elif rec.spatial_baseline_id:
        sb_rec = storage.get_spatial_baseline(rec.spatial_baseline_id, owner_id=client_id)
        if sb_rec is not None and sb_rec.spatial_baseline.reference_ods_by_freq:
            cand = min(
                sb_rec.spatial_baseline.reference_ods_by_freq.values(),
                key=lambda o: abs(o.frequency_hz - eff_freq),
            )
            if abs(cand.frequency_hz - eff_freq) <= 2.0:
                base_ods = cand

    try:
        ods = extract_ods(
            csd,
            eff_freq,
            validity=validity,
            reference_sensor_id=eff_ref,
            min_coherence=eff_coh,
            baseline_ods=base_ods,
        )
        pos_map, fw, fh = _extract_positions_and_dims(rec)
        vf = compute_vibefield(
            ods,
            pos_map,
            grid_width=eff_gw,
            grid_height=eff_gh,
            frame_width=fw,
            frame_height=fh,
            baseline_ods=base_ods,
            interpolation_method=eff_method,
            validity=validity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return sanitize_json({"run_id": run_id, **vf.to_dict()})


@router.post("/transient/analyze")
def analyze_transient_route(
    http_request: Request,
    request: TransientAnalyzeRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Run synchronized multi-point tracking + complex STFT + Mode A/B Campbell diagram analysis."""
    if request.upload_id and not storage.can_access_upload(request.upload_id, client_id):
        raise HTTPException(status_code=404, detail=f"Upload '{request.upload_id}' not found")
    v_path = _resolve_mesh_video_source(
        request.preset_id, request.upload_id, request.video_path, manager.uploads_dir
    )
    cal = _resolve_calibration(request.calibration_id, request.calibration, storage, owner_id=client_id)
    try:
        sensors = [VirtualSensorSpec.from_dict(s.model_dump()) for s in request.sensors]
        with HEAVY_CV_SEMAPHORE:
            mesh_res = analyse_video_mesh(
                v_path,
                sensors,
                fps_override=request.fps_override,
                nperseg=min(request.nperseg, 512),
                shutter_mode=request.shutter_mode,
                exposure_us=request.exposure_us,
                row_readout_us=request.row_readout_us,
                calibration=cal,
            )
        ts = mesh_res["timeseries"]
        target_ids = list(mesh_res["target_sensor_ids"])
        if not target_ids:
            raise HTTPException(
                status_code=422, detail="At least one TARGET virtual sensor is required for transient STFT"
            )
        disp_source = (
            mesh_res["disp_mm"]
            if mesh_res.get("disp_mm") is not None
            else mesh_res["ego_compensated_px"]
        )
        transient_units = "mm" if mesh_res.get("disp_mm") is not None else "px"
        sig_mat, mask_mat, pos_map, axis_col = project_target_displacements(
            mesh_res["sensors"],
            target_ids,
            disp_source,
            ts.valid_mask,
        )
        stft = compute_multipoint_stft(
            sig_mat,
            fs_hz=float(mesh_res["fps_used"]),
            sensor_ids=target_ids,
            nperseg=request.nperseg,
            overlap_frac=request.overlap_frac,
            f_max_hz=request.f_max_hz,
            axis_valid_mask=mask_mat,
        )
        campbell = build_campbell_analysis(
            stft,
            rpm_trace_t_s=request.rpm_trace_t_s,
            rpm_trace_rpm=request.rpm_trace_rpm,
            orders=tuple(float(o) for o in request.orders),
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    validity = MeasurementValidity.from_dict(mesh_res["measurement_validity"])
    acq = mesh_res["acquisition_metadata"]
    fw = int(acq.get("width") or 1280)
    fh = int(acq.get("height") or 720)
    transient_id = f"tr_{uuid.uuid4().hex[:10]}"

    _cache_transient_entry(
        http_request,
        transient_id,
        {
            "stft": stft,
            "validity": validity,
            "sensor_positions_px": pos_map,
            "frame_width": fw,
            "frame_height": fh,
            "ods_units": transient_units,
            "owner_id": client_id,
        },
    )

    out_payload = sanitize_json(
        {
            "transient_id": transient_id,
            "frames_analysed": int(mesh_res["frames_analysed"]),
            "fps_used": float(mesh_res["fps_used"]),
            "ods_units": transient_units,
            "analysis_axis": "y" if axis_col == 1 else "x",
            "frame_width": fw,
            "frame_height": fh,
            "sensor_positions_px": {k: list(v) for k, v in pos_map.items()},
            "measurement_validity": mesh_res["measurement_validity"],
            "ego_motion": mesh_res["ego_motion"],
            "stft": stft.to_dict(include_complex=request.include_complex_stft),
            "campbell": campbell.to_dict(),
        }
    )
    del mesh_res, sig_mat, mask_mat
    gc.collect()
    return out_payload


@router.post("/transient/ods-slice")
def extract_transient_ods_slice_route(
    http_request: Request,
    request: TransientOdsSliceRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Extract time-localized transient ODS and Convex-Hull VibeField at (time_s, freq_hz)."""
    stft_obj = None
    validity: MeasurementValidity | None = None
    pos_map: dict[str, tuple[float, float]] = {}
    fw = 1280
    fh = 720

    if request.transient_id:
        cached = _get_transient_entry(http_request, request.transient_id, owner_id=client_id)
        if cached is None:
            raise HTTPException(
                status_code=404,
                detail=f"Transient session '{request.transient_id}' not found or expired",
            )
        stft_obj = cached["stft"]
        validity = cached["validity"]
        pos_map = cached["sensor_positions_px"]
        fw = int(cached["frame_width"])
        fh = int(cached["frame_height"])
    elif request.run_id:
        rec = storage.get_mesh_run(request.run_id, owner_id=client_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Mesh run '{request.run_id}' not found")
        if not rec.npz_rel_path:
            raise HTTPException(status_code=400, detail=f"Mesh run '{request.run_id}' has no NPZ artifact")
        try:
            arrays = storage.load_mesh_arrays(rec.npz_rel_path)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"NPZ artifact missing for run '{request.run_id}'")
        if arrays.ego_comp_px is None or not arrays.csd_sensor_ids or len(arrays.timestamps_s) < 16:
            raise HTTPException(
                status_code=400, detail=f"Mesh run '{request.run_id}' lacks multi-target trajectories"
            )
        dt_s = float(np.median(np.diff(arrays.timestamps_s)))
        fs_hz = 1.0 / dt_s if dt_s > 0.0 else float(rec.summary.get("fps_used") or 30.0)
        disp_arr = arrays.disp_mm if arrays.disp_mm is not None else arrays.ego_comp_px
        vm_arr = (
            arrays.valid_frame_mask
            if arrays.valid_frame_mask is not None
            else np.ones((len(arrays.sensor_ids), len(arrays.timestamps_s)), dtype=bool)
        )
        sig_mat, mask_mat, pos_map, _ = project_target_displacements(
            rec.summary.get("sensors") or [],
            arrays.csd_sensor_ids,
            disp_arr,
            vm_arr,
            all_sensor_ids=arrays.sensor_ids,
        )
        try:
            stft_obj = compute_multipoint_stft(
                sig_mat,
                fs_hz=fs_hz,
                sensor_ids=arrays.csd_sensor_ids,
                nperseg=min(request.nperseg, sig_mat.shape[1]),
                overlap_frac=request.overlap_frac,
                axis_valid_mask=mask_mat,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        validity = MeasurementValidity.from_dict(rec.validity) if rec.validity else None
        _, fw, fh = _extract_positions_and_dims(rec)
    elif request.sensors and (request.video_path or request.preset_id or request.upload_id):
        if request.upload_id and not storage.can_access_upload(request.upload_id, client_id):
            raise HTTPException(status_code=404, detail=f"Upload '{request.upload_id}' not found")
        v_path = _resolve_mesh_video_source(
            request.preset_id, request.upload_id, request.video_path, manager.uploads_dir
        )
        try:
            sensors = [VirtualSensorSpec.from_dict(s.model_dump()) for s in request.sensors]
            with HEAVY_CV_SEMAPHORE:
                mesh_res = analyse_video_mesh(
                    v_path,
                    sensors,
                    fps_override=request.fps_override,
                    nperseg=min(request.nperseg, 256),
                )
            ts = mesh_res["timeseries"]
            target_ids = list(mesh_res["target_sensor_ids"])
            sig_mat, mask_mat, pos_map, _ = project_target_displacements(
                mesh_res["sensors"],
                target_ids,
                mesh_res["ego_compensated_px"],
                ts.valid_mask,
            )
            stft_obj = compute_multipoint_stft(
                sig_mat,
                fs_hz=float(mesh_res["fps_used"]),
                sensor_ids=target_ids,
                nperseg=min(request.nperseg, sig_mat.shape[1]),
                overlap_frac=request.overlap_frac,
                axis_valid_mask=mask_mat,
            )
            validity = MeasurementValidity.from_dict(mesh_res["measurement_validity"])
            acq = mesh_res["acquisition_metadata"]
            fw = int(acq.get("width") or 1280)
            fh = int(acq.get("height") or 720)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide 'transient_id', 'run_id', or a video source with 'sensors'",
        )

    try:
        ods = extract_transient_ods_at_time(
            stft_obj,
            time_s=request.time_s,
            freq_hz=request.freq_hz,
            validity=validity,
            neighbor_time_bins=request.neighbor_time_bins,
            reference_sensor_id=request.reference_sensor_id,
            min_coherence=request.min_coherence,
            order_multiple=request.order_multiple,
        )
        vf = compute_vibefield(
            ods,
            pos_map,
            grid_width=request.grid_width,
            grid_height=request.grid_height,
            frame_width=fw,
            frame_height=fh,
            interpolation_method=request.interpolation_method,
            validity=validity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return sanitize_json(
        {
            "time_s": float(request.time_s),
            "freq_hz": float(request.freq_hz),
            "ods": ods.to_dict(),
            "vibefield": vf.to_dict(),
        }
    )


@router.post("/disturbance-lab/run")
def run_disturbance_lab_route(
    request: DisturbanceLabRunRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Run real perturbed optical experiments or Operating Boundary sweep through full metrology gates."""
    if request.upload_id and not storage.can_access_upload(request.upload_id, client_id):
        raise HTTPException(status_code=404, detail=f"Upload '{request.upload_id}' not found")
    v_path = _resolve_mesh_video_source(
        request.preset_id, request.upload_id, request.video_path, manager.uploads_dir
    )
    cal = _resolve_calibration(request.calibration_id, request.calibration, storage, owner_id=client_id)
    eff_max_frames = min(int(request.max_frames or 72), 300)
    try:
        sensors = [VirtualSensorSpec.from_dict(s.model_dump()) for s in request.sensors]
        cfg = DisturbanceConfig(**request.config.model_dump())

        if request.sweep_param is not None:
            if not request.sweep_values:
                raise HTTPException(
                    status_code=422, detail="sweep_values must be non-empty when sweep_param is set"
                )
            with HEAVY_CV_SEMAPHORE:
                curve = run_disturbance_sweep(
                    v_path,
                    sensors,
                    request.sweep_param,
                    request.sweep_values,
                    base_config=cfg,
                    calibration=cal,
                    fps_override=request.fps_override,
                    nperseg=request.nperseg,
                    nominal_rpm=request.nominal_rpm,
                    exposure_us=request.exposure_us,
                    max_frames=eff_max_frames,
                )
            out_sweep = sanitize_json({"mode": "sweep", "sweep": curve.to_dict()})
            del curve
            gc.collect()
            return out_sweep

        with HEAVY_CV_SEMAPHORE:
            exp = run_disturbance_experiment(
                v_path,
                sensors,
                cfg,
                calibration=cal,
                fps_override=request.fps_override,
                nperseg=request.nperseg,
                nominal_rpm=request.nominal_rpm,
                exposure_us=request.exposure_us,
                max_frames=eff_max_frames,
            )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    out_single = sanitize_json({"mode": "single", "result": exp.to_dict()})
    del exp
    gc.collect()
    return out_single
