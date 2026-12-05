#!/usr/bin/env python3
"""M5 Cross-Check Audit: Apples-to-Apples V1 vs. V2 Benchmark Suite.

Compares V1 (`analyse_video` / `PhaseCorrelationTracker` with `upsampled_zncc` + 1-anchor subtraction)
against:
  - V2-Auto (`analyse_video_mesh` with structure-tensor `ICGN_2D` / `DIRECTIONAL_1D`)
  - V2-UZNCC (`analyse_video_mesh` with `tracker_algo="UPSAMPLED_ZNCC"`, isolating mesh/ego/validity from tracker)

Across:
  1. All 9 steady-speed Kang 500 FPS recordings (`1000/2000/3000 RPM`, `Unb1-Unb3`) using
     template-matched physical ROIs aligned across camera shifts (fair comparison on `Unb2`),
     plus an explicit diagnosis of `2000rpm` `PARALLAX_EXCEEDS_SNR` on `A1_base_center`.
  2. `data/portable/` (`baseline.mp4`, `changed.mp4`, `camera_only.mp4`) comparing default thresholds
     vs tuned H.264 threshold and 1-anchor vs 4-wide-anchor geometries.
  3. Synthetic ground-truth stress cases (`phasesight/synthetic.py`): exact Fourier-shift sub-pixel
     accuracy (`uint8 + sigma=0.5`), 25-deg tilted-plane `mm` accuracy, 0.3-deg camera roll,
     rolling-shutter gate, and depth-parallax negative control.

Never modifies `phasesight/` or weakens gates; records all regressions and wins objectively.
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phasesight.analysis import analyse_displacement, classify_signal_quality  # noqa: E402
from phasesight.baseline import SpatialBaseline, compare_ods_to_spatial_baseline  # noqa: E402
from phasesight.calibration import fit_planar_homography, transform_displacement_px_to_mm  # noqa: E402
from phasesight.capture import compute_frequency_envelope  # noqa: E402
from phasesight.diagnostics import run_two_layer_diagnostics  # noqa: E402
from phasesight.ego_motion import compensate_ego_motion  # noqa: E402
from phasesight.metrology import evaluate_mesh_metrology  # noqa: E402
from phasesight.synthetic import (  # noqa: E402
    generate_camera_shake_mesh_scene,
    generate_tilted_plane_motion,
)
from phasesight.tracker import PhaseCorrelationTracker, ROI  # noqa: E402
from phasesight.video import analyse_video, analyse_video_mesh  # noqa: E402
from phasesight.virtual_sensors import (  # noqa: E402
    AcquisitionMetadata,
    Directional1DDICTracker,
    ICGNDICTracker,
    OdsResult,
    UpsampledZNCCTemplateTracker,
    VirtualSensorSpec,
)


ROTOR_VIDEOS_DIR = REPO_ROOT / "data" / "rotor_dataset" / "Raw videos"
SENSOR_REF_JSON = REPO_ROOT / "reports" / "rotor_dataset_benchmark" / "sensor_reference_analysis.json"
PORTABLE_DIR = REPO_ROOT / "data" / "portable"
OUT_JSON = REPO_ROOT / "reports" / "v2_benchmark" / "v1_vs_v2_audit.json"


def _load_sensor_ref() -> dict[str, Any]:
    raw = json.loads(SENSOR_REF_JSON.read_text(encoding="utf-8"))
    return {entry["file"].replace(".csv", ""): entry for entry in raw}


def _match_roi_to_frame(
    ref_gray: np.ndarray,
    curr_gray: np.ndarray,
    ref_roi: ROI,
    *,
    search_pad_x: int = 80,
    search_pad_y: int = 140,
) -> tuple[ROI, float]:
    h, w = curr_gray.shape[:2]
    x0 = max(0, ref_roi.x - search_pad_x)
    y0 = max(0, ref_roi.y - search_pad_y)
    x1 = min(w, ref_roi.x + ref_roi.width + search_pad_x)
    y1 = min(h, ref_roi.y + ref_roi.height + search_pad_y)
    tpl = ref_roi.crop(ref_gray)
    res = cv2.matchTemplate(curr_gray[y0:y1, x0:x1], tpl, cv2.TM_CCOEFF_NORMED)
    _, corr, _, loc = cv2.minMaxLoc(res)
    return ROI(x0 + int(loc[0]), y0 + int(loc[1]), ref_roi.width, ref_roi.height), float(corr)


def _pick_v1_best_axis(v1_res: dict[str, Any]) -> tuple[float | None, float, float, str, str]:
    """Return (freq_hz, rms_px, prominence_db, best_axis_name, best_quality) preferring VALID highest RMS."""
    candidates: list[tuple[str, float, float, float, str]] = []
    for ax_key, label in (("y_axis", "Y"), ("x_axis", "X")):
        ax = v1_res.get(ax_key) or {}
        f_dom = ax.get("dominant_frequency_hz")
        rms = float(ax.get("rms_displacement_px") or 0.0)
        db = float(ax.get("peak_to_median_db") or 0.0)
        qual = str(ax.get("signal_quality") or "UNKNOWN")
        if f_dom is not None and math.isfinite(float(f_dom)):
            candidates.append((label, float(f_dom), rms, db, qual))
    if not candidates:
        return (None, 0.0, 0.0, "none", "INVALID")
    # Match benchmark convention: pick VALID axis if available, else highest RMS
    valid_cands = [c for c in candidates if c[4] == "VALID"]
    pool = valid_cands if valid_cands else candidates
    best = max(pool, key=lambda c: c[2])
    vec_rms = math.sqrt(sum(c[2] ** 2 for c in candidates))
    return (best[1], vec_rms, best[3], best[0], best[4])


def _pick_v2_axis(s_entry: dict[str, Any]) -> tuple[float | None, float, float, str]:
    """Return (freq_hz, vec_rms_px, best_prominence_db, signal_quality)."""
    candidates: list[tuple[float, float, float, str]] = []
    for ax_name in ("y_axis", "x_axis"):
        ax = s_entry.get(ax_name)
        if not isinstance(ax, dict):
            continue
        f_dom = ax.get("dominant_frequency_hz")
        rms = float(ax.get("rms_displacement_px") or 0.0)
        db = float(ax.get("peak_to_median_db") or 0.0)
        qual = str(ax.get("signal_quality") or "UNKNOWN")
        if f_dom is not None and math.isfinite(float(f_dom)) and float(f_dom) > 0.0:
            candidates.append((float(f_dom), rms, db, qual))
    if not candidates:
        return (None, 0.0, 0.0, str(s_entry.get("spectrum_status") or "REJECTED"))
    valid_cands = [c for c in candidates if c[3] == "VALID"]
    pool = valid_cands if valid_cands else candidates
    best = max(pool, key=lambda c: c[1])
    vec_rms = math.sqrt(sum(c[1] ** 2 for c in candidates))
    return (best[0], vec_rms, best[2], best[3])


def _run_v1_and_collect_metrics(
    video_path: Path,
    target_roi: ROI,
    anchor_roi: ROI,
    *,
    fps_override: float | None,
    nperseg: int,
    tmp_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = analyse_video(
        video_path,
        target_roi=target_roi,
        anchor_roi=anchor_roi,
        output_dir=tmp_dir,
        fps_override=fps_override,
        nperseg=nperseg,
    )
    elapsed_s = time.perf_counter() - t0
    frames_total = int(res.get("frames_total") or res.get("frames_analysed") or 0)
    frames_valid = int(res.get("frames_analysed") or 0)
    valid_frac = (frames_valid / frames_total) if frames_total > 0 else 1.0
    freq_hz, vec_rms_px, prom_db, best_ax, best_qual = _pick_v1_best_axis(res)
    return {
        "runtime_s": round(elapsed_s, 3),
        "frames_total": frames_total,
        "frames_analysed": frames_valid,
        "valid_frame_fraction": round(valid_frac, 4),
        "mean_min_phase_response": round(float(res.get("mean_min_phase_correlation_response") or 0.0), 4),
        "best_axis": best_ax,
        "best_freq_hz": round(freq_hz, 3) if freq_hz is not None else None,
        "vec_rms_px": round(vec_rms_px, 5),
        "x_rms_px": round(float((res.get("x_axis") or {}).get("rms_displacement_px") or 0.0), 5),
        "y_rms_px": round(float((res.get("y_axis") or {}).get("rms_displacement_px") or 0.0), 5),
        "x_freq_hz": round(float((res.get("x_axis") or {}).get("dominant_frequency_hz") or 0.0), 3) if (res.get("x_axis") or {}).get("dominant_frequency_hz") else None,
        "y_freq_hz": round(float((res.get("y_axis") or {}).get("dominant_frequency_hz") or 0.0), 3) if (res.get("y_axis") or {}).get("dominant_frequency_hz") else None,
        "x_db": round(float((res.get("x_axis") or {}).get("peak_to_median_db") or 0.0), 2),
        "y_db": round(float((res.get("y_axis") or {}).get("peak_to_median_db") or 0.0), 2),
        "x_quality": str((res.get("x_axis") or {}).get("signal_quality") or "UNKNOWN"),
        "y_quality": str((res.get("y_axis") or {}).get("signal_quality") or "UNKNOWN"),
        "best_prominence_db": round(prom_db, 2),
        "best_quality": best_qual,
    }


def _extract_v2_sensor_summary(s_entry: dict[str, Any]) -> dict[str, Any]:
    freq_hz, vec_rms_px, prom_db, qual = _pick_v2_axis(s_entry)
    x_ax = s_entry.get("x_axis") or {}
    y_ax = s_entry.get("y_axis") or {}
    # Pick synchronous 1X readout from primary axis matching dominant axis
    best_ax_dict = x_ax if (float(x_ax.get("rms_displacement_px") or 0.0) >= float(y_ax.get("rms_displacement_px") or 0.0) and x_ax) else y_ax
    sync_1x_hz = best_ax_dict.get("synchronous_1x_frequency_hz") if isinstance(best_ax_dict, dict) else None
    sync_1x_amp = best_ax_dict.get("synchronous_1x_amplitude") if isinstance(best_ax_dict, dict) else None
    sync_1x_snr = best_ax_dict.get("synchronous_1x_snr_db") if isinstance(best_ax_dict, dict) else None
    return {
        "classification": s_entry["texture_score"]["classification"],
        "dof_mode": s_entry["spec"]["dof_mode"],
        "valid_frame_fraction": round(float(s_entry["valid_frame_fraction"]), 4),
        "mean_valid_zncc": round(float(s_entry["mean_valid_zncc"]), 4),
        "spectrum_status": s_entry["spectrum_status"],
        "best_freq_hz": round(freq_hz, 3) if freq_hz is not None else None,
        "vec_rms_px": round(vec_rms_px, 5),
        "x_rms_px": round(float(x_ax.get("rms_displacement_px") or 0.0), 5) if x_ax else None,
        "y_rms_px": round(float(y_ax.get("rms_displacement_px") or 0.0), 5) if y_ax else None,
        "x_db": round(float(x_ax.get("peak_to_median_db") or 0.0), 2) if x_ax else None,
        "y_db": round(float(y_ax.get("peak_to_median_db") or 0.0), 2) if y_ax else None,
        "best_prominence_db": round(prom_db, 2),
        "best_quality": qual,
        "synchronous_1x_frequency_hz": round(float(sync_1x_hz), 3) if sync_1x_hz is not None else None,
        "synchronous_1x_amplitude_px": round(float(sync_1x_amp), 5) if sync_1x_amp is not None else None,
        "synchronous_1x_snr_db": round(float(sync_1x_snr), 2) if sync_1x_snr is not None else None,
    }


def benchmark_kang_apples_to_apples() -> dict[str, Any]:
    """Run all 9 Kang steady conditions with matched physical ROIs across V1, V2-Auto, and V2-UZNCC."""
    ref_map = _load_sensor_ref()
    ref_avi = ROTOR_VIDEOS_DIR / "1000rpm-Unb1.avi"
    cap0 = cv2.VideoCapture(str(ref_avi))
    ok, f0 = cap0.read()
    cap0.release()
    if not ok:
        raise RuntimeError(f"Could not read reference frame from {ref_avi}")
    ref_gray = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)

    # Canonical physical boxes anchored to 1000rpm-Unb1 frame coordinates
    canon_targets = {
        "T4_span1_left": ROI(250, 460, 64, 64),   # Ch1 (unsaturated all speeds)
        "T1_span1_mid": ROI(600, 460, 64, 64),    # Ch2 (primary span1 mid; Ch2 saturated @2000rpm)
        "T2_span2_mid": ROI(720, 460, 64, 64),    # Ch3 (horizontal 1D shaft edge)
        "T3_span2_right": ROI(850, 460, 64, 64),  # Ch4 (unsaturated all speeds)
    }
    canon_anchors = {
        "A1_base_center": ROI(600, 560, 64, 64),
        "A2_pedestal1": ROI(210, 380, 48, 48),
        "A3_pedestal2": ROI(910, 440, 48, 48),
    }

    conditions = [
        ("1000rpm-Unb1", 1000.0),
        ("1000rpm-Unb2", 1000.0),
        ("1000rpm-Unb3", 1000.0),
        ("2000rpm-Unb1", 2000.0),
        ("2000rpm-Unb2", 2000.0),
        ("2000rpm-Unb3", 2000.0),
        ("3000rpm-Unb1", 3000.0),
        ("3000rpm-Unb2", 3000.0),
        ("3000rpm-Unb3", 3000.0),
    ]

    rows: list[dict[str, Any]] = []
    parallax_diag: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="v1v2_kang_") as tmp_root:
        tmp_dir = Path(tmp_root)
        for cond, rpm in conditions:
            v_path = ROTOR_VIDEOS_DIR / f"{cond}.avi"
            cap = cv2.VideoCapture(str(v_path))
            ok, fc = cap.read()
            cap.release()
            assert ok
            curr_gray = cv2.cvtColor(fc, cv2.COLOR_BGR2GRAY)

            matched_rois: dict[str, ROI] = {}
            matched_corrs: dict[str, float] = {}
            # First align the 2D landmark anchors/targets
            if "Unb2" in cond:
                a1_roi, a1_corr = _match_roi_to_frame(ref_gray, curr_gray, canon_anchors["A1_base_center"])
                dx_shift = a1_roi.x - canon_anchors["A1_base_center"].x
                dy_shift = a1_roi.y - canon_anchors["A1_base_center"].y
                for name, roi in {**canon_targets, **canon_anchors}.items():
                    if name == "T2_span2_mid":
                        # Restrict horizontal search around global shift so 1D horizontal edge doesn't slide in X
                        guess = ROI(roi.x + dx_shift, roi.y + dy_shift, roi.width, roi.height)
                        m_roi, m_corr = _match_roi_to_frame(ref_gray, curr_gray, roi, search_pad_x=25, search_pad_y=120)
                        if abs(m_roi.x - guess.x) > 25:
                            m_roi = guess
                        matched_rois[name] = m_roi
                        matched_corrs[name] = round(m_corr, 4)
                    else:
                        m_roi, m_corr = _match_roi_to_frame(ref_gray, curr_gray, roi)
                        matched_rois[name] = m_roi
                        matched_corrs[name] = round(m_corr, 4)
            else:
                for name, roi in {**canon_targets, **canon_anchors}.items():
                    matched_rois[name] = roi
                    matched_corrs[name] = 1.0

            a1 = matched_rois["A1_base_center"]
            nom_hz = rpm / 60.0
            ref_entry = ref_map[cond]
            ref_ch1_hz = float(ref_entry["channels"][0]["fundamental_1x_fft_hz"])
            ref_ch1_rms = float(ref_entry["channels"][0]["rms_displacement"])
            ref_ch2_hz = float(ref_entry["channels"][1]["fundamental_1x_fft_hz"])
            ref_ch2_rms = float(ref_entry["channels"][1]["rms_displacement"])
            ref_ch4_hz = float(ref_entry["channels"][3]["fundamental_1x_fft_hz"])
            ref_ch4_rms = float(ref_entry["channels"][3]["rms_displacement"])

            # 1) V1 runs on primary unsaturated channels T1 (->Ch2) and T3 (->Ch4)
            v1_t1 = _run_v1_and_collect_metrics(
                v_path, matched_rois["T1_span1_mid"], a1, fps_override=500.0, nperseg=128, tmp_dir=tmp_dir / f"{cond}_t1"
            )
            v1_t3 = _run_v1_and_collect_metrics(
                v_path, matched_rois["T3_span2_right"], a1, fps_override=500.0, nperseg=128, tmp_dir=tmp_dir / f"{cond}_t3"
            )

            # 2) Build V2 mesh specs (4 targets + A1_base_center)
            def _make_specs(algo: str) -> list[VirtualSensorSpec]:
                out = []
                for sid, r in [
                    ("T4_span1_left", matched_rois["T4_span1_left"]),
                    ("T1_span1_mid", matched_rois["T1_span1_mid"]),
                    ("T2_span2_mid", matched_rois["T2_span2_mid"]),
                    ("T3_span2_right", matched_rois["T3_span2_right"]),
                ]:
                    out.append(
                        VirtualSensorSpec(
                            sensor_id=sid,
                            label=sid,
                            role="TARGET",
                            asset_id="kang_rotor",
                            bbox_xywh=(r.x, r.y, r.width, r.height),
                            ref_center_px=(r.x + r.width / 2.0, r.y + r.height / 2.0),
                            tracker_algo=algo,  # type: ignore[arg-type]
                            plane_relation="COPLANAR_VERIFIED",
                        )
                    )
                out.append(
                    VirtualSensorSpec(
                        sensor_id="A1_base_center",
                        label="A1_base_center",
                        role="STATIC_ANCHOR",
                        asset_id="kang_rotor",
                        bbox_xywh=(a1.x, a1.y, a1.width, a1.height),
                        ref_center_px=(a1.x + a1.width / 2.0, a1.y + a1.height / 2.0),
                        tracker_algo=algo,  # type: ignore[arg-type]
                        plane_relation="UNKNOWN_DEPTH",
                    )
                )
                return out

            t0 = time.perf_counter()
            v2_auto_res = analyse_video_mesh(
                v_path,
                _make_specs("AUTO"),
                fps_override=500.0,
                nperseg=128,
                shutter_mode="GLOBAL",
                ods_frequencies_hz=[nom_hz],
                nominal_rpm=float(rpm),
            )
            v2_auto_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            v2_uz_res = analyse_video_mesh(
                v_path,
                _make_specs("UPSAMPLED_ZNCC"),
                fps_override=500.0,
                nperseg=128,
                shutter_mode="GLOBAL",
                ods_frequencies_hz=[nom_hz],
                nominal_rpm=float(rpm),
            )
            v2_uz_s = time.perf_counter() - t0

            auto_map = {s["spec"]["sensor_id"]: _extract_v2_sensor_summary(s) for s in v2_auto_res["sensors"]}
            uz_map = {s["spec"]["sensor_id"]: _extract_v2_sensor_summary(s) for s in v2_uz_res["sensors"]}

            rows.append(
                {
                    "condition": cond,
                    "rpm": rpm,
                    "matched_rois": {k: [r.x, r.y, r.width, r.height] for k, r in matched_rois.items()},
                    "matched_corrs": matched_corrs,
                    "ref": {
                        "ch1_1x_hz": ref_ch1_hz,
                        "ch1_rms_mm": ref_ch1_rms,
                        "ch2_1x_hz": ref_ch2_hz,
                        "ch2_rms_mm": ref_ch2_rms,
                        "ch2_saturated": bool(ref_entry["channels"][1].get("is_clipped_or_saturated")),
                        "ch4_1x_hz": ref_ch4_hz,
                        "ch4_rms_mm": ref_ch4_rms,
                    },
                    "v1": {
                        "t1_ch2": v1_t1,
                        "t3_ch4": v1_t3,
                        "runtime_single_s": v1_t1["runtime_s"],
                        "runtime_est_4targets_s": round(4.0 * v1_t1["runtime_s"], 3),
                    },
                    "v2_auto": {
                        "runtime_4targets_s": round(v2_auto_s, 3),
                        "validity_state": v2_auto_res["measurement_validity"]["validity_state"],
                        "validity_reasons": v2_auto_res["measurement_validity"]["reasons"],
                        "ego_tier": v2_auto_res["ego_motion"]["tier_used"],
                        "anchor_rms_px": round(float(v2_auto_res["ego_motion"]["anchor_rms_px"]), 4),
                        "parallax_status": v2_auto_res["ego_motion"]["parallax_assessment"]["status"],
                        "sensors": auto_map,
                    },
                    "v2_uzncc": {
                        "runtime_4targets_s": round(v2_uz_s, 3),
                        "validity_state": v2_uz_res["measurement_validity"]["validity_state"],
                        "validity_reasons": v2_uz_res["measurement_validity"]["reasons"],
                        "ego_tier": v2_uz_res["ego_motion"]["tier_used"],
                        "anchor_rms_px": round(float(v2_uz_res["ego_motion"]["anchor_rms_px"]), 4),
                        "parallax_status": v2_uz_res["ego_motion"]["parallax_assessment"]["status"],
                        "sensors": uz_map,
                    },
                }
            )

            # Deep diagnostic on Unb1 across speeds (1000/2000/3000) for all 3 anchors (A1, A2, A3)
            if "Unb1" in cond or "2000rpm" in cond:
                anc_specs = [
                    VirtualSensorSpec(
                        sensor_id=aid,
                        label=aid,
                        role="STATIC_ANCHOR",
                        asset_id="kang_rotor",
                        bbox_xywh=(r.x, r.y, r.width, r.height),
                        ref_center_px=(r.x + r.width / 2.0, r.y + r.height / 2.0),
                        plane_relation="UNKNOWN_DEPTH",
                    )
                    for aid, r in [
                        ("A1_base_center", matched_rois["A1_base_center"]),
                        ("A2_pedestal1", matched_rois["A2_pedestal1"]),
                        ("A3_pedestal2", matched_rois["A3_pedestal2"]),
                    ]
                ]
                tgt_specs = [
                    VirtualSensorSpec(
                        sensor_id=sid,
                        label=sid,
                        role="TARGET",
                        asset_id="kang_rotor",
                        bbox_xywh=(matched_rois[sid].x, matched_rois[sid].y, 64, 64),
                        ref_center_px=(matched_rois[sid].x + 32.0, matched_rois[sid].y + 32.0),
                        plane_relation="COPLANAR_VERIFIED",
                    )
                    for sid in ("T1_span1_mid", "T3_span2_right", "T4_span1_left")
                ]
                res_3a = analyse_video_mesh(
                    v_path,
                    tgt_specs + anc_specs,
                    fps_override=500.0,
                    nperseg=128,
                    shutter_mode="GLOBAL",
                    nominal_rpm=float(rpm),
                )
                ts_a = res_3a["timeseries"]
                a1_idx = ts_a.sensor_ids.index("A1_base_center")
                a1_raw = ts_a.raw_px[a1_idx]
                a1_zero_mean_rms = float(np.sqrt(np.mean(np.sum((a1_raw - np.mean(a1_raw, axis=0)) ** 2, axis=1))))
                a1_ref0_rms = float(np.sqrt(np.mean(np.sum(a1_raw ** 2, axis=1))))
                a1_summary = next(s for s in res_3a["sensors"] if s["spec"]["sensor_id"] == "A1_base_center")
                # Also check anchor_3a vs 1a
                parallax_diag.append(
                    {
                        "condition": cond,
                        "v2_1anchor_validity": v2_auto_res["measurement_validity"]["validity_state"],
                        "v2_1anchor_parallax": v2_auto_res["ego_motion"]["parallax_assessment"],
                        "v2_1anchor_anchor_rms_px": round(float(v2_auto_res["ego_motion"]["anchor_rms_px"]), 4),
                        "a1_demean_rms_px": round(a1_zero_mean_rms, 4),
                        "a1_ref0_rms_px": round(a1_ref0_rms, 4),
                        "a1_x_freq_hz": (a1_summary.get("x_axis") or {}).get("dominant_frequency_hz"),
                        "a1_y_freq_hz": (a1_summary.get("y_axis") or {}).get("dominant_frequency_hz"),
                        "a1_y_db": (a1_summary.get("y_axis") or {}).get("peak_to_median_db"),
                        "v2_3anchor_tier": res_3a["ego_motion"]["tier_used"],
                        "v2_3anchor_used": res_3a["ego_motion"]["used_anchor_ids"],
                        "v2_3anchor_contaminated": res_3a["ego_motion"]["contaminated_anchor_ids"],
                        "v2_3anchor_parallax": res_3a["ego_motion"]["parallax_assessment"]["status"],
                        "v2_3anchor_validity": res_3a["measurement_validity"]["validity_state"],
                    }
                )

    return {"conditions": rows, "parallax_2000rpm_diagnosis": parallax_diag}


def benchmark_portable() -> dict[str, Any]:
    """Compare V1 vs V2 (ICGN_2D & UPSAMPLED_ZNCC) on data/portable/ baseline/changed/camera_only."""
    t_v1_roi = ROI(360, 110, 160, 160)
    a_v1_roi = ROI(60, 100, 160, 160)

    def _wide_specs(algo: str) -> list[VirtualSensorSpec]:
        return [
            VirtualSensorSpec(sensor_id="T1_top", label="T1", role="TARGET", asset_id="p", bbox_xywh=(360, 110, 80, 80), ref_center_px=(400.0, 150.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="T2_right", label="T2", role="TARGET", asset_id="p", bbox_xywh=(440, 110, 80, 80), ref_center_px=(480.0, 150.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="T3_low", label="T3", role="TARGET", asset_id="p", bbox_xywh=(360, 190, 80, 80), ref_center_px=(400.0, 230.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="A_TL", label="A_TL", role="STATIC_ANCHOR", asset_id="p", bbox_xywh=(40, 20, 80, 80), ref_center_px=(80.0, 60.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="A_BL", label="A_BL", role="STATIC_ANCHOR", asset_id="p", bbox_xywh=(40, 260, 80, 80), ref_center_px=(80.0, 300.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="A_TR", label="A_TR", role="STATIC_ANCHOR", asset_id="p", bbox_xywh=(520, 20, 80, 80), ref_center_px=(560.0, 60.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="A_BR", label="A_BR", role="STATIC_ANCHOR", asset_id="p", bbox_xywh=(520, 260, 80, 80), ref_center_px=(560.0, 300.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
        ]

    def _single_v1_box_specs(algo: str) -> list[VirtualSensorSpec]:
        return [
            VirtualSensorSpec(sensor_id="T1_v1box", label="T1_v1box", role="TARGET", asset_id="p", bbox_xywh=(360, 110, 160, 160), ref_center_px=(440.0, 190.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
            VirtualSensorSpec(sensor_id="A1_v1box", label="A1_v1box", role="STATIC_ANCHOR", asset_id="p", bbox_xywh=(60, 100, 160, 160), ref_center_px=(140.0, 180.0), tracker_algo=algo, plane_relation="COPLANAR_VERIFIED"),  # type: ignore[arg-type]
        ]

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="v1v2_port_") as tmp_root:
        tmp_dir = Path(tmp_root)
        for clip in ("baseline.mp4", "changed.mp4", "camera_only.mp4"):
            vp = PORTABLE_DIR / clip
            v1_metrics = _run_v1_and_collect_metrics(
                vp, t_v1_roi, a_v1_roi, fps_override=None, nperseg=128, tmp_dir=tmp_dir / clip
            )

            # V2 default (min_zncc=0.85) on 160x160 V1 box + wide 80x80 mesh
            clip_res: dict[str, Any] = {"v1": v1_metrics}
            for mode_tag, specs, zncc_thresh in [
                ("v2_icgn_default_wide", _wide_specs("AUTO"), None),
                ("v2_icgn_zncc85_wide", _wide_specs("AUTO"), 0.85),
                ("v2_uzncc_default_wide", _wide_specs("UPSAMPLED_ZNCC"), None),
                ("v2_icgn_default_1anc_v1box", _single_v1_box_specs("AUTO"), None),
                ("v2_uzncc_default_1anc_v1box", _single_v1_box_specs("UPSAMPLED_ZNCC"), None),
            ]:
                t0 = time.perf_counter()
                kwargs: dict[str, Any] = {
                    "nperseg": 128,
                    "shutter_mode": "GLOBAL",
                    "ods_frequencies_hz": [8.5],
                    "nominal_rpm": 510.0,
                }
                if zncc_thresh is not None:
                    kwargs["min_zncc"] = zncc_thresh
                res = analyse_video_mesh(
                    vp,
                    specs,
                    **kwargs,
                )
                elapsed_s = time.perf_counter() - t0
                diag = run_two_layer_diagnostics(res, nominal_rpm=510.0)
                t0_sum = _extract_v2_sensor_summary(res["sensors"][0])
                clip_res[mode_tag] = {
                    "runtime_s": round(elapsed_s, 3),
                    "validity_state": res["measurement_validity"]["validity_state"],
                    "validity_reasons": res["measurement_validity"]["reasons"],
                    "ego_tier": res["ego_motion"]["tier_used"],
                    "contaminated_anchor_ids": res["ego_motion"]["contaminated_anchor_ids"],
                    "anchor_rms_px": round(float(res["ego_motion"]["anchor_rms_px"]), 4),
                    "loao_rmse_px": round(float(res["ego_motion"]["loao_rmse_px"]), 4) if res["ego_motion"]["loao_rmse_px"] is not None else None,
                    "t0": t0_sum,
                    "layer1_status": diag.layer1_physics.status,
                    "layer1_hypotheses": [h.hypothesis_id for h in diag.layer1_physics.hypotheses],
                    "layer2_ml_status": (diag.layer2_ml or {}).get("status"),
                }
            out[clip] = clip_res

        # Compute changed/baseline surge ratios where valid
        surge = {}
        surge["v1_x_ratio"] = round(
            out["changed.mp4"]["v1"]["x_rms_px"] / max(out["baseline.mp4"]["v1"]["x_rms_px"], 1e-9), 3
        )
        for tag in (
            "v2_icgn_default_wide",
            "v2_icgn_zncc85_wide",
            "v2_uzncc_default_wide",
            "v2_icgn_default_1anc_v1box",
            "v2_uzncc_default_1anc_v1box",
        ):
            b_x = out["baseline.mp4"][tag]["t0"].get("x_rms_px")
            c_x = out["changed.mp4"][tag]["t0"].get("x_rms_px")
            surge[tag] = round(c_x / max(b_x, 1e-9), 3) if (b_x and c_x) else None
        out["surge_ratios_changed_over_baseline"] = surge
    return out


def benchmark_synthetic_cases() -> dict[str, Any]:
    """Run synthetic subpixel, 25-deg tilted-plane, 0.3-deg roll, rolling-shutter, and parallax controls."""
    # C1: Exact Fourier shift synthetic speckle + uint8 + sigma=0.5
    rng = np.random.default_rng(100)
    h_img, w_img = 256, 256
    noise = rng.normal(0.0, 1.0, (h_img, w_img))
    fy = np.fft.fftfreq(h_img)[:, None]
    fx = np.fft.fftfreq(w_img)[None, :]
    r_freq = np.hypot(fy, fx)
    band = np.exp(-0.5 * ((r_freq - 0.14) / 0.06) ** 2)
    band[0, 0] = 0.0
    patch = np.real(np.fft.ifft2(np.fft.fft2(noise) * band))
    patch = (patch - patch.mean()) / (patch.std() + 1e-9) * 40.5 + 127.0
    patch_clipped = np.clip(patch, 5.0, 250.0)
    P_fft = np.fft.fft2(patch_clipped)
    ky = np.fft.fftfreq(h_img)[:, None]
    kx = np.fft.fftfreq(w_img)[None, :]

    fs = 60.0
    n_fr = 300
    t_arr = np.arange(n_fr, dtype=np.float64) / fs
    freqs_rfft = np.fft.rfftfreq(n_fr, 1.0 / fs)
    idx_1x = int(np.argmin(np.abs(freqs_rfft - 8.5)))
    idx_2x = int(np.argmin(np.abs(freqs_rfft - 17.0)))
    idx_3x = int(np.argmin(np.abs(freqs_rfft - 25.5)))

    subpixel_rows: list[dict[str, Any]] = []
    roi_box = ROI(96, 96, 64, 64)
    dummy_anchor = ROI(16, 16, 64, 64)
    for amp in (0.10, 0.20, 0.35, 0.50):
        dx_true = amp * np.sin(2.0 * math.pi * 8.5 * t_arr)
        frames_u8: list[np.ndarray] = []
        for dx_k in dx_true:
            shifted = np.real(np.fft.ifft2(P_fft * np.exp(-2j * np.pi * kx * dx_k)))
            # Keep ROI region shifted, top-left anchor fixed
            frame = patch_clipped.copy()
            frame[80:180, 80:180] = shifted[80:180, 80:180]
            q = np.clip(np.round(frame + rng.normal(0.0, 0.5, frame.shape)), 0.0, 255.0).astype(np.uint8)
            frames_u8.append(q)

        # Evaluate V1 PhaseCorrelationTracker, V2 ICGN_2D, V2 Directional1D, V2 UpsampledZNCCTemplateTracker
        pt = PhaseCorrelationTracker(frames_u8[0], roi_box, dummy_anchor, grid_size=2)
        ic = ICGNDICTracker(frames_u8[0], (96, 96, 64, 64))
        d1 = Directional1DDICTracker(frames_u8[0], (96, 96, 64, 64), (1.0, 0.0))
        uz = UpsampledZNCCTemplateTracker(frames_u8[0], (96, 96, 64, 64))

        metrics_for_amp: dict[str, Any] = {"amp_px": amp}
        for mname, fn in [
            ("v1_phase_corr_upsampled_zncc", lambda f, k: pt.process(f, k / fs).target_dx_px),
            ("v2_icgn_2d", lambda f, k: ic.track(f).dx_px),
            ("v2_directional_1d", lambda f, k: d1.track(f).scalar_disp_px),
            ("v2_upsampled_zncc", lambda f, k: uz.track(f).dx_px),
        ]:
            t0 = time.perf_counter()
            est = np.array([fn(fr, k) for k, fr in enumerate(frames_u8)], dtype=np.float64)
            ms_per_frame = (time.perf_counter() - t0) * 1000.0 / n_fr
            valid_e = np.isfinite(est)
            rmse = float(np.sqrt(np.mean((est[valid_e] - dx_true[valid_e]) ** 2)))
            gain = float(np.std(est[valid_e]) / np.std(dx_true))
            spec = np.abs(np.fft.rfft(est - np.mean(est)))
            a1 = float(spec[idx_1x]) + 1e-12
            thd_pct = 100.0 * math.hypot(float(spec[idx_2x]), float(spec[idx_3x])) / a1
            metrics_for_amp[mname] = {
                "rmse_px": round(rmse, 5),
                "gain_ratio": round(gain, 4),
                "thd_2x3x_pct": round(thd_pct, 2),
                "ms_per_frame": round(ms_per_frame, 3),
            }
        subpixel_rows.append(metrics_for_amp)

    # C2: 25-deg tilted-plane mm error: V1 scalar center vs V2 planar homography Jacobian
    tilt = generate_tilted_plane_motion(tilt_deg=25.0, amplitude_mm=0.25)
    cal = fit_planar_homography(
        tilt.cal_image_points_px,
        tilt.cal_world_points_mm,
        calibration_id="audit_tilt25",
    )
    v1_q_errs = []
    v2_q_errs = []
    for q in range(4):
        true_mm = tilt.quadrant_disp_mm[q]
        true_rms = float(np.sqrt(np.mean(np.sum(true_mm ** 2, axis=1))))
        v1_pred_mm = tilt.quadrant_disp_px[q] * tilt.center_scalar_mm_per_px
        v2_pred_mm, _ = transform_displacement_px_to_mm(
            tilt.quadrant_disp_px[q], tilt.quadrant_centers_px[q], cal
        )
        v1_rmse = float(np.sqrt(np.mean(np.sum((v1_pred_mm - true_mm) ** 2, axis=1))))
        v2_rmse = float(np.sqrt(np.mean(np.sum((v2_pred_mm - true_mm) ** 2, axis=1))))
        v1_q_errs.append(100.0 * v1_rmse / true_rms)
        v2_q_errs.append(100.0 * v2_rmse / true_rms)

    # C3: 0.3-deg camera-roll shake attenuation: V1 1-anchor subtraction vs V2 Tier 3 homography
    shake = generate_camera_shake_mesh_scene(
        mode="clean_coplanar", roll_deg=0.3, translation_amp_px=(0.8, 0.5), target_vib_amp_px=0.25
    )
    raw_t0 = np.asarray(shake.timeseries.raw_px[0], dtype=np.float64)
    anc0 = np.asarray(shake.timeseries.raw_px[2], dtype=np.float64)
    truth0 = np.asarray(shake.structural_truth_px[0], dtype=np.float64)
    v1_res_t0 = raw_t0 - anc0
    ego_v2 = compensate_ego_motion(shake.timeseries, shake.sensors)
    v2_res_t0 = ego_v2.compensated_px[0]
    uncomp_err_rms = float(np.sqrt(np.mean(np.sum((raw_t0 - truth0) ** 2, axis=1))))
    v1_err_rms = float(np.sqrt(np.mean(np.sum((v1_res_t0 - truth0) ** 2, axis=1))))
    v2_err_rms = float(np.sqrt(np.mean(np.sum((v2_res_t0 - truth0) ** 2, axis=1))))

    # C4: Rolling-shutter phase skew & parallax negative controls
    roll_meta = AcquisitionMetadata(
        camera_id="rolling_test",
        width=1280,
        height=800,
        nominal_fps=60.0,
        measured_fps=60.0,
        timestamp_jitter_ratio=0.0,
        dropped_frame_fraction=0.0,
        shutter_mode="ROLLING",
        exposure_us=2000.0,
        row_readout_us=20.0,  # 800 rows * 20us = 16ms frame readout skew
    )
    roll_env = compute_frequency_envelope(roll_meta, window_duration_s=5.0, max_vertical_sensor_span_px=400.0)
    dummy_specs = [
        VirtualSensorSpec(sensor_id="T1", label="T1", role="TARGET", asset_id="r", bbox_xywh=(100, 100, 40, 40), ref_center_px=(120.0, 120.0), plane_relation="COPLANAR_VERIFIED"),
        VirtualSensorSpec(sensor_id="T2", label="T2", role="TARGET", asset_id="r", bbox_xywh=(100, 500, 40, 40), ref_center_px=(120.0, 520.0), plane_relation="COPLANAR_VERIFIED"),
    ]
    roll_val, _, _ = evaluate_mesh_metrology(roll_meta, roll_env, dummy_specs)

    ptrap = generate_camera_shake_mesh_scene(
        mode="parallax_trap", roll_deg=0.0, translation_amp_px=(1.0, 0.4), target_vib_amp_px=0.0, parallax_depth_scale=0.35
    )
    ptrap_ego = compensate_ego_motion(ptrap.timeseries, ptrap.sensors)
    ptrap_env = compute_frequency_envelope(
        AcquisitionMetadata("pt", 640, 360, 60.0, 60.0, 0.0, 0.0, "GLOBAL"), window_duration_s=3.0
    )
    ptrap_val, _, _ = evaluate_mesh_metrology(
        AcquisitionMetadata("pt", 640, 360, 60.0, 60.0, 0.0, 0.0, "GLOBAL"),
        ptrap_env,
        ptrap.sensors,
        timeseries=ptrap.timeseries,
        ego_motion=ptrap_ego,
    )

    return {
        "c1_subpixel_u8_noise": subpixel_rows,
        "c2_tilted_plane_25deg": {
            "v1_scalar_max_quad_err_pct": round(max(v1_q_errs), 2),
            "v1_scalar_per_quad_pct": [round(x, 2) for x in v1_q_errs],
            "v2_homography_max_quad_err_pct": round(max(v2_q_errs), 4),
        },
        "c3_camera_roll_0p3deg": {
            "uncompensated_rmse_px": round(uncomp_err_rms, 4),
            "v1_1anchor_rmse_px": round(v1_err_rms, 4),
            "v2_tier3_homography_rmse_px": round(v2_err_rms, 4),
            "v1_attenuation_db": round(20.0 * math.log10(uncomp_err_rms / max(v1_err_rms, 1e-9)), 2),
            "v2_attenuation_db": round(20.0 * math.log10(uncomp_err_rms / max(v2_err_rms, 1e-9)), 2),
        },
        "c4_negative_controls": {
            "rolling_shutter_400px_span": {
                "f_max_hz": round(roll_env.f_max_hz, 2),
                "phase_f_max_hz": round(roll_env.phase_f_max_hz or 0.0, 2),
                "validity_state": roll_val.validity_state,
                "permitted_analyses": roll_val.permitted_analyses,
                "reasons": roll_val.reasons,
                "v1_behavior": "Ignores rolling-shutter inter-row skew completely",
            },
            "parallax_trap_d_scale_0p35": {
                "parallax_status": ptrap_ego.parallax_assessment.status,
                "u_parallax_px": round(ptrap_ego.parallax_assessment.u_parallax_px, 4),
                "validity_state": ptrap_val.validity_state,
                "ml_permitted": "ML_DIAGNOSTICS" in ptrap_val.permitted_analyses,
                "v1_behavior": "Treats far-wall 0.35x translation as true plane shake, leaving 0.65x distortion",
            },
        },
    }


def main() -> None:
    print("Running Kang 500 FPS matched-ROI V1 vs V2 comparison...")
    kang = benchmark_kang_apples_to_apples()
    print("Running data/portable/ V1 vs V2 comparison...")
    portable = benchmark_portable()
    print("Running synthetic ground-truth comparison...")
    synth = benchmark_synthetic_cases()

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "kang_matched_roi": kang,
        "portable": portable,
        "synthetic": synth,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
