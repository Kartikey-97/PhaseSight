"""Tiered multi-anchor ego-motion compensation, contaminated-anchor exclusion, and LOAO residual."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence

import cv2
import numpy as np
from scipy import signal

from phasesight.calibration.intrinsics import undistort_points_px
from phasesight.ego_motion.parallax import ParallaxAssessment, assess_parallax
from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries
from phasesight.virtual_sensors.models import CameraCalibration, VirtualSensorSpec


EgoMotionTier = Literal[
    "NONE",
    "TIER1_TRANSLATION",
    "TIER2_SIMILARITY",
    "TIER3_HOMOGRAPHY",
]


@dataclass(frozen=True)
class EgoMotionResult:
    """Result of tiered multi-anchor ego-motion compensation on target virtual sensors."""

    tier_used: EgoMotionTier
    compensated_px: np.ndarray  # (M_target, T, 2) float64
    ego_predicted_px: np.ndarray  # (M_target, T, 2) float64
    anchor_rms_px: float
    loao_rmse_px: float | None
    contaminated_anchor_ids: list[str]
    used_anchor_ids: list[str]
    parallax_assessment: ParallaxAssessment
    anchor_roll_deg_rms: float = 0.0
    anchor_translation_rms_px: float = 0.0
    rotational_edge_disp_rms_px: float = 0.0
    is_rotational_instability: bool = False

    def to_dict(self, *, include_arrays: bool = False) -> dict[str, Any]:
        """Serialize ego-motion result summary (and optionally arrays) to JSON-safe dict."""
        payload: dict[str, Any] = {
            "tier_used": self.tier_used,
            "anchor_rms_px": float(self.anchor_rms_px),
            "loao_rmse_px": float(self.loao_rmse_px) if self.loao_rmse_px is not None else None,
            "contaminated_anchor_ids": list(self.contaminated_anchor_ids),
            "used_anchor_ids": list(self.used_anchor_ids),
            "parallax_assessment": self.parallax_assessment.to_dict(),
            "anchor_roll_deg_rms": float(self.anchor_roll_deg_rms),
            "anchor_translation_rms_px": float(self.anchor_translation_rms_px),
            "rotational_edge_disp_rms_px": float(self.rotational_edge_disp_rms_px),
            "is_rotational_instability": bool(self.is_rotational_instability),
        }
        if include_arrays:
            payload["compensated_px"] = self.compensated_px.tolist()
            payload["ego_predicted_px"] = self.ego_predicted_px.tolist()
        return payload


def _is_non_collinear_points(pts: np.ndarray, *, min_tri_height: float = 2.0) -> bool:
    """Return True if pts contains >= 4 points with at least one 4-point subset in general position."""
    n = len(pts)
    if n < 4:
        return False
    centered = pts - np.mean(pts, axis=0)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    s1 = float(svals[0])
    s2 = float(svals[1]) if len(svals) > 1 else 0.0
    if not (s1 > 1e-6 and s2 >= min_tri_height and (s2 / s1) >= 1e-3):
        return False

    from itertools import combinations

    def _tri_h(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ab = float(np.linalg.norm(b - a))
        bc = float(np.linalg.norm(c - b))
        ca = float(np.linalg.norm(a - c))
        max_edge = max(ab, bc, ca)
        if max_edge <= 1e-9:
            return 0.0
        twice_area = abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
        return twice_area / max_edge

    # Check extreme convex/bounding points first so regular grids (e.g. 9x6) validate in O(N),
    # then fall back to first 70 combinations (exact for N <= 8)
    centroid = np.mean(pts, axis=0)
    rad_dist = np.linalg.norm(pts - centroid, axis=1)
    extreme_idx: list[int] = []
    for cand_idx in (
        int(np.argmin(pts[:, 0] + pts[:, 1])),
        int(np.argmax(pts[:, 0] + pts[:, 1])),
        int(np.argmin(pts[:, 0] - pts[:, 1])),
        int(np.argmax(pts[:, 0] - pts[:, 1])),
        int(np.argmin(pts[:, 0])),
        int(np.argmax(pts[:, 0])),
        int(np.argmin(pts[:, 1])),
        int(np.argmax(pts[:, 1])),
        int(np.argmax(rad_dist)),
    ):
        if cand_idx not in extreme_idx:
            extreme_idx.append(cand_idx)
    for quad_idx in combinations(extreme_idx, 4):
        q = pts[list(quad_idx)]
        if min(_tri_h(q[i], q[j], q[k]) for i, j, k in combinations(range(4), 3)) >= min_tri_height:
            return True

    for idx_checked, quad_idx in enumerate(combinations(range(n), 4)):
        if idx_checked >= 70 and n > 8:
            break
        q = pts[list(quad_idx)]
        if min(_tri_h(q[i], q[j], q[k]) for i, j, k in combinations(range(4), 3)) >= min_tri_height:
            return True
    return False


def _fit_similarity_huber(
    ref_pts: np.ndarray,
    cur_pts: np.ndarray,
    query_pts: np.ndarray,
    *,
    max_irls_iters: int = 5,
) -> np.ndarray:
    """Fit 4-DOF 2D similarity (translation + roll + scale) via Huber IRLS."""
    n = len(ref_pts)
    if n == 0 or len(query_pts) == 0:
        return np.zeros((len(query_pts), 2), dtype=np.float64)
    if n == 1:
        disp = cur_pts[0] - ref_pts[0]
        return np.tile(disp, (len(query_pts), 1))

    a_mat = np.empty((2 * n, 4), dtype=np.float64)
    b_vec = np.empty(2 * n, dtype=np.float64)
    for i in range(n):
        u, v = ref_pts[i]
        up, vp = cur_pts[i]
        a_mat[2 * i] = (u, -v, 1.0, 0.0)
        a_mat[2 * i + 1] = (v, u, 0.0, 1.0)
        b_vec[2 * i] = up
        b_vec[2 * i + 1] = vp

    params, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    if n >= 3:
        weights = np.ones(n, dtype=np.float64)
        for _ in range(max_irls_iters):
            pred = a_mat @ params
            res_xy = (b_vec - pred).reshape(n, 2)
            norms = np.linalg.norm(res_xy, axis=1)
            mad = float(np.median(norms))
            delta = 1.345 * max(1.4826 * mad, 0.02)
            new_weights = np.where(norms <= delta, 1.0, delta / np.maximum(norms, 1e-12))
            if np.allclose(new_weights, weights, rtol=1e-3, atol=1e-4):
                break
            weights = new_weights
            sqrt_w = np.repeat(np.sqrt(weights), 2)[:, None]
            params, *_ = np.linalg.lstsq(a_mat * sqrt_w, b_vec * sqrt_w[:, 0], rcond=None)

    a_s, b_s, tx_s, ty_s = params
    q_u = query_pts[:, 0]
    q_v = query_pts[:, 1]
    pred_u = a_s * q_u - b_s * q_v + tx_s
    pred_v = b_s * q_u + a_s * q_v + ty_s
    return np.column_stack([pred_u - q_u, pred_v - q_v])


def _fit_homography_robust(
    ref_pts: np.ndarray,
    cur_pts: np.ndarray,
    query_pts: np.ndarray,
) -> np.ndarray:
    """Fit 8-DOF planar homography via RANSAC + LM (falling back to Similarity if degenerate)."""
    if len(query_pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(ref_pts) < 4 or not _is_non_collinear_points(ref_pts):
        return _fit_similarity_huber(ref_pts, cur_pts, query_pts)

    method = 0 if len(ref_pts) == 4 else cv2.RANSAC
    h_mat, mask = cv2.findHomography(
        ref_pts.astype(np.float64),
        cur_pts.astype(np.float64),
        method=method,
        ransacReprojThreshold=0.75,
    )
    if h_mat is None or h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        return _fit_similarity_huber(ref_pts, cur_pts, query_pts)
    if abs(float(np.linalg.det(h_mat))) <= 1e-12:
        return _fit_similarity_huber(ref_pts, cur_pts, query_pts)

    # If >4 anchors and RANSAC rejected outliers, refit clean least-squares homography on inliers
    if mask is not None and len(ref_pts) > 4:
        inliers = mask.reshape(-1) > 0
        if int(np.sum(inliers)) >= 4 and _is_non_collinear_points(ref_pts[inliers]):
            h_refined, _ = cv2.findHomography(
                ref_pts[inliers].astype(np.float64),
                cur_pts[inliers].astype(np.float64),
                method=0,
            )
            if (
                h_refined is not None
                and np.all(np.isfinite(h_refined))
                and abs(float(np.linalg.det(h_refined))) > 1e-12
            ):
                h_mat = h_refined

    hom = np.column_stack([query_pts, np.ones(len(query_pts), dtype=np.float64)]) @ h_mat.T
    w = hom[:, 2]
    if np.any(np.abs(w) <= 1e-9) or (np.any(w > 0.0) and np.any(w < 0.0)):
        return _fit_similarity_huber(ref_pts, cur_pts, query_pts)

    pred_q = hom[:, :2] / w[:, None]
    return pred_q - query_pts


def _predict_ego_motion_frame(
    ref_pts: np.ndarray,
    disp_pts: np.ndarray,
    query_pts: np.ndarray,
    *,
    allow_homography: bool = True,
) -> np.ndarray:
    """Predict ego displacement at query_pts from valid anchor displacements on one frame."""
    k = len(ref_pts)
    if k == 0 or len(query_pts) == 0:
        return np.zeros((len(query_pts), 2), dtype=np.float64)
    if k == 1:
        return np.tile(disp_pts[0], (len(query_pts), 1))
    cur_pts = ref_pts + disp_pts
    if k >= 4 and allow_homography and _is_non_collinear_points(ref_pts):
        return _fit_homography_robust(ref_pts, cur_pts, query_pts)
    return _fit_similarity_huber(ref_pts, cur_pts, query_pts)


def _interpolate_invalid_for_spectral(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).copy()
    if np.all(mask):
        return arr
    valid_idx = np.flatnonzero(mask)
    if len(valid_idx) == 0:
        return np.zeros_like(arr)
    return np.interp(np.arange(len(arr)), valid_idx, arr[valid_idx])


def _max_dominant_target_coherence(
    residual_xy: np.ndarray,
    target_comp_xy: np.ndarray,
    timestamps_s: np.ndarray,
) -> float:
    """Compute max coherence between anchor LOAO residual and target vibration at target peak bins."""
    n = len(timestamps_s)
    if n < 8 or len(target_comp_xy) == 0:
        return 0.0

    dt = np.diff(timestamps_s)
    med_dt = float(np.median(dt)) if len(dt) > 0 else 0.0
    fs = (1.0 / med_dt) if med_dt > 0.0 else 30.0

    max_coh = 0.0
    if n < 24:
        for t_idx in range(len(target_comp_xy)):
            for axis in (0, 1):
                a_sig = signal.detrend(residual_xy[:, axis], type="linear")
                b_sig = signal.detrend(target_comp_xy[t_idx, :, axis], type="linear")
                if np.std(a_sig) <= 1e-9 or np.std(b_sig) <= 1e-9:
                    continue
                corr = float(np.corrcoef(a_sig, b_sig)[0, 1])
                if math.isfinite(corr):
                    max_coh = max(max_coh, corr * corr)
        return max_coh

    nperseg = min(128, max(16, n // 3))
    for t_idx in range(len(target_comp_xy)):
        for axis in (0, 1):
            a_sig = signal.detrend(residual_xy[:, axis], type="linear")
            b_sig = signal.detrend(target_comp_xy[t_idx, :, axis], type="linear")
            if np.std(a_sig) <= 1e-7 or np.std(b_sig) <= 1e-7:
                continue
            freqs, psd_b = signal.welch(
                b_sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
            )
            _, coh = signal.coherence(
                a_sig, b_sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
            )
            band = (freqs >= 0.5) & (freqs <= 0.45 * fs)
            if not np.any(band):
                band = freqs > 0.0
            if not np.any(band):
                continue
            psd_band = psd_b[band]
            max_psd = float(np.max(psd_band))
            if max_psd <= 1e-18:
                continue
            dom_mask = band & (psd_b >= 0.25 * float(np.max(psd_b[band])))
            if np.any(dom_mask):
                cand = float(np.max(coh[dom_mask]))
                if math.isfinite(cand):
                    max_coh = max(max_coh, cand)
    return max_coh


def _detect_contaminated_anchors(
    active_anchor_indices: list[int],
    anchor_ids: list[str],
    ref_centers: np.ndarray,
    disp_undist: np.ndarray,
    valid_mask: np.ndarray,
    target_indices: list[int],
    timestamps_s: np.ndarray,
    *,
    coherence_thresh: float,
    disagreement_ratio: float,
) -> tuple[list[int], list[str]]:
    """Iteratively exclude static anchors exhibiting target-coherent motion while disagreeing with peers."""
    remaining = list(active_anchor_indices)
    contaminated_ids: list[str] = []
    n_frames = len(timestamps_s)

    while len(remaining) >= 3 and len(target_indices) >= 1:
        loao_res_series: dict[int, np.ndarray] = {}
        loao_rms: dict[int, float] = {}

        for hold_idx in remaining:
            peers = [j for j in remaining if j != hold_idx]
            res_arr = np.full((n_frames, 2), np.nan, dtype=np.float64)
            for k in range(n_frames):
                if not valid_mask[hold_idx, k]:
                    continue
                valid_peers = [j for j in peers if valid_mask[j, k]]
                if len(valid_peers) < 2:
                    continue
                pred = _predict_ego_motion_frame(
                    ref_centers[valid_peers],
                    disp_undist[valid_peers, k, :],
                    ref_centers[[hold_idx]],
                    allow_homography=False,
                )[0]
                res_arr[k] = disp_undist[hold_idx, k, :] - pred

            valid_k = np.all(np.isfinite(res_arr), axis=1)
            if int(np.sum(valid_k)) < 8:
                loao_rms[hold_idx] = 0.0
                loao_res_series[hold_idx] = np.zeros((n_frames, 2), dtype=np.float64)
            else:
                loao_rms[hold_idx] = float(
                    np.sqrt(np.mean(np.sum(res_arr[valid_k] ** 2, axis=1)))
                )
                filled = np.column_stack(
                    [
                        _interpolate_invalid_for_spectral(res_arr[:, 0], valid_k),
                        _interpolate_invalid_for_spectral(res_arr[:, 1], valid_k),
                    ]
                )
                loao_res_series[hold_idx] = filled

        # Check candidate with largest LOAO residual
        worst_idx = max(remaining, key=lambda idx: loao_rms[idx])
        other_rms = [loao_rms[j] for j in remaining if j != worst_idx]
        med_other = float(np.median(other_rms)) if other_rms else 0.0
        if loao_rms[worst_idx] <= max(0.05, disagreement_ratio * max(med_other, 0.01)):
            break

        # Build clean-peer compensated target trace (using peers != worst_idx) to isolate target motion
        peers = [j for j in remaining if j != worst_idx]
        tgt_comp = np.zeros((len(target_indices), n_frames, 2), dtype=np.float64)
        for ti, t_idx in enumerate(target_indices):
            t_series = np.full((n_frames, 2), np.nan, dtype=np.float64)
            for k in range(n_frames):
                if not valid_mask[t_idx, k]:
                    continue
                valid_peers = [j for j in peers if valid_mask[j, k]]
                if len(valid_peers) == 0:
                    continue
                ego_t = _predict_ego_motion_frame(
                    ref_centers[valid_peers],
                    disp_undist[valid_peers, k, :],
                    ref_centers[[t_idx]],
                    allow_homography=False,
                )[0]
                t_series[k] = disp_undist[t_idx, k, :] - ego_t
            t_valid = np.all(np.isfinite(t_series), axis=1)
            tgt_comp[ti, :, 0] = _interpolate_invalid_for_spectral(t_series[:, 0], t_valid)
            tgt_comp[ti, :, 1] = _interpolate_invalid_for_spectral(t_series[:, 1], t_valid)

        coh = _max_dominant_target_coherence(loao_res_series[worst_idx], tgt_comp, timestamps_s)
        if coh > float(coherence_thresh):
            contaminated_ids.append(anchor_ids[worst_idx])
            remaining.remove(worst_idx)
        else:
            break

    # Fix 3: Extend pairwise contamination check to n == 2 active 2D_FULL anchors
    if len(remaining) == 2 and len(target_indices) >= 1 and n_frames >= 8:
        idx_a, idx_b = remaining
        vm_a = valid_mask[idx_a] & np.all(np.isfinite(disp_undist[idx_a]), axis=1)
        vm_b = valid_mask[idx_b] & np.all(np.isfinite(disp_undist[idx_b]), axis=1)
        if int(np.sum(vm_a)) >= 8 and int(np.sum(vm_b)) >= 8:
            dem_a = disp_undist[idx_a, vm_a, :] - np.mean(disp_undist[idx_a, vm_a, :], axis=0)
            dem_b = disp_undist[idx_b, vm_b, :] - np.mean(disp_undist[idx_b, vm_b, :], axis=0)
            rms_a = float(np.sqrt(np.mean(np.sum(dem_a ** 2, axis=1))))
            rms_b = float(np.sqrt(np.mean(np.sum(dem_b ** 2, axis=1))))
            loud_idx, rms_loud, quiet_idx, rms_quiet = (
                (idx_a, rms_a, idx_b, rms_b) if rms_a >= rms_b else (idx_b, rms_b, idx_a, rms_a)
            )
            asymmetric = (rms_loud >= 3.0 * max(rms_quiet, 1e-6) and rms_loud > 0.05) or (
                rms_quiet < 0.025 and rms_loud > 0.05
            )
            if asymmetric:
                joint_vm = vm_a & vm_b
                if int(np.sum(joint_vm)) >= 8:
                    diff_raw = disp_undist[loud_idx] - disp_undist[quiet_idx]
                    diff_centered = diff_raw - np.mean(diff_raw[joint_vm], axis=0)
                    loud_res = np.column_stack(
                        [
                            _interpolate_invalid_for_spectral(diff_centered[:, 0], joint_vm),
                            _interpolate_invalid_for_spectral(diff_centered[:, 1], joint_vm),
                        ]
                    )
                    tgt_comp = np.zeros((len(target_indices), n_frames, 2), dtype=np.float64)
                    for ti, t_idx in enumerate(target_indices):
                        t_series = np.full((n_frames, 2), np.nan, dtype=np.float64)
                        for k in range(n_frames):
                            if not (valid_mask[t_idx, k] and valid_mask[quiet_idx, k]):
                                continue
                            ego_t = _predict_ego_motion_frame(
                                ref_centers[[quiet_idx]],
                                disp_undist[[quiet_idx], k, :],
                                ref_centers[[t_idx]],
                                allow_homography=False,
                            )[0]
                            t_series[k] = disp_undist[t_idx, k, :] - ego_t
                        t_valid = np.all(np.isfinite(t_series), axis=1)
                        tgt_comp[ti, :, 0] = _interpolate_invalid_for_spectral(t_series[:, 0], t_valid)
                        tgt_comp[ti, :, 1] = _interpolate_invalid_for_spectral(t_series[:, 1], t_valid)
                    coh_2 = _max_dominant_target_coherence(loud_res, tgt_comp, timestamps_s)
                    if coh_2 >= float(coherence_thresh):
                        contaminated_ids.append(anchor_ids[loud_idx])
                        remaining.remove(loud_idx)

    return remaining, contaminated_ids


def _has_narrowband_tonal_prominence(
    trace_xy: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    min_prom_db: float = 10.0,
) -> bool:
    """Return True if either axis of an interpolated trace has >= min_prom_db Welch prominence."""
    n = len(timestamps_s)
    if n < 24:
        return False
    dt = np.diff(timestamps_s)
    med_dt = float(np.median(dt)) if len(dt) > 0 else 0.0
    if med_dt <= 0.0:
        return False
    fs = 1.0 / med_dt
    nperseg = min(128, max(24, n // 3))
    for axis in (0, 1):
        sig = signal.detrend(trace_xy[:, axis], type="linear")
        if np.std(sig) <= 1e-7:
            continue
        freqs, psd = signal.welch(
            sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
        )
        band = (freqs >= 0.5) & (freqs <= 0.45 * fs)
        if not np.any(band):
            band = freqs > 0.0
        idx_band = np.flatnonzero(band)
        if len(idx_band) < 4:
            continue
        pk = int(idx_band[np.argmax(psd[idx_band])])
        bg = idx_band[np.abs(idx_band - pk) > 2]
        if len(bg) == 0:
            continue
        med_bg = max(float(np.median(psd[bg])), 1e-30)
        prom_db = 10.0 * math.log10(max(float(psd[pk]), 1e-30) / med_bg)
        if prom_db >= float(min_prom_db):
            return True
    return False


def _max_tonal_anchor_target_coherence(
    anc_xy: np.ndarray,
    target_comp_xy: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    min_prom_db: float = 10.0,
) -> float:
    """Return max anchor-target coherence ONLY at bins where the anchor itself exhibits a true
    narrowband tonal peak (excluding monotonic 1/f low-frequency drift skirts at bin 1..2) AND
    the target exhibits dominant vibration energy."""
    n = len(timestamps_s)
    if n < 24 or len(target_comp_xy) == 0:
        return 0.0
    dt = np.diff(timestamps_s)
    med_dt = float(np.median(dt)) if len(dt) > 0 else 0.0
    if med_dt <= 0.0:
        return 0.0
    fs = 1.0 / med_dt
    nperseg = min(128, max(24, n // 3))

    # 1. Identify true narrowband tonal bins per axis on the anchor (strictly excluding DC bin 0
    #    and monotonic 1/f low-frequency drift skirts).
    anc_tonal_bins: dict[int, set[int]] = {0: set(), 1: set()}
    for axis in (0, 1):
        a_sig = signal.detrend(anc_xy[:, axis], type="linear")
        if np.std(a_sig) <= 1e-7:
            continue
        freqs, psd_a = signal.welch(
            a_sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
        )
        band = (freqs >= 0.5) & (freqs <= 0.45 * fs)
        idx_band = np.flatnonzero(band)
        if len(idx_band) < 4:
            continue

        # Find genuine interior local maxima (b >= 2) plus sharp bin-1 tones (>= 6 dB drop to bin 2)
        local_peaks: set[int] = set()
        for b in idx_band:
            b_i = int(b)
            val = float(psd_a[b_i])
            if val <= 1e-30:
                continue
            if b_i <= 1:
                if b_i == 1 and (b_i + 1) < len(psd_a) and val >= 4.0 * max(float(psd_a[b_i + 1]), 1e-30):
                    local_peaks.add(b_i)
            else:
                left_v = float(psd_a[b_i - 1])
                right_v = float(psd_a[b_i + 1]) if (b_i + 1) < len(psd_a) else 0.0
                if val >= left_v and val >= right_v:
                    local_peaks.add(b_i)

        # Include local peaks and their +/-1 bin leakage shoulders (for interior peaks >= 2)
        # whenever prominence over broadband background exceeds min_prom_db.
        candidate_bins: set[int] = set(local_peaks)
        for pk in local_peaks:
            if pk >= 2:
                if (pk - 1) >= 2:
                    candidate_bins.add(pk - 1)
                if (pk + 1) < len(psd_a):
                    candidate_bins.add(pk + 1)

        band_set = {int(b) for b in idx_band}
        for b_i in candidate_bins & band_set:
            val = float(psd_a[b_i])
            if val <= 1e-30:
                continue
            bg = idx_band[np.abs(idx_band - b_i) > 2]
            if len(bg) == 0:
                continue
            med_bg = max(float(np.median(psd_a[bg])), 1e-30)
            prom_db = 10.0 * math.log10(val / med_bg)
            if prom_db >= float(min_prom_db):
                anc_tonal_bins[axis].add(b_i)

    # 2. Measure anchor-target coherence strictly on bins shared by anchor tonal peaks & target dominant peaks.
    max_coh = 0.0
    for t_idx in range(len(target_comp_xy)):
        for axis in (0, 1):
            if not anc_tonal_bins[axis]:
                continue
            a_sig = signal.detrend(anc_xy[:, axis], type="linear")
            b_sig = signal.detrend(target_comp_xy[t_idx, :, axis], type="linear")
            if np.std(a_sig) <= 1e-7 or np.std(b_sig) <= 1e-7:
                continue
            freqs, psd_b = signal.welch(
                b_sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
            )
            _, coh = signal.coherence(
                a_sig, b_sig, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant"
            )
            band = (freqs >= 0.5) & (freqs <= 0.45 * fs)
            if not np.any(band):
                continue
            max_psd_b = float(np.max(psd_b[band]))
            if max_psd_b <= 1e-18:
                continue
            dom_bins = {int(b) for b in np.flatnonzero(band & (psd_b >= 0.25 * max_psd_b))}
            for b_i in dom_bins & anc_tonal_bins[axis]:
                cand = float(coh[b_i])
                if math.isfinite(cand):
                    max_coh = max(max_coh, cand)
    return max_coh


def _detect_resonant_used_anchors(
    used_anchors: list[int],
    ordered_specs: list[VirtualSensorSpec],
    disp_undist: np.ndarray,
    valid_mask: np.ndarray,
    compensated_targets: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    coherence_thresh: float = 0.5,
) -> list[str]:
    """Identify active used anchors whose narrowband resonance couples coherently into targets."""
    n_used = len(used_anchors)
    n_targets, n_frames, _ = compensated_targets.shape
    if n_used == 0 or n_targets == 0 or n_frames < 24:
        return []

    tgt_filled = np.zeros_like(compensated_targets)
    per_target_rms: list[float] = []
    for ti in range(n_targets):
        vm_t = np.all(np.isfinite(compensated_targets[ti]), axis=1)
        if int(np.sum(vm_t)) >= 8:
            centered_t = compensated_targets[ti, vm_t, :] - np.mean(compensated_targets[ti, vm_t, :], axis=0)
            per_target_rms.append(float(np.sqrt(np.mean(np.sum(centered_t ** 2, axis=1)))))
            t_mean = np.mean(compensated_targets[ti, vm_t, :], axis=0)
            t_cent = compensated_targets[ti] - t_mean
            ax_rms_x = float(np.sqrt(np.mean(centered_t[:, 0] ** 2)))
            ax_rms_y = float(np.sqrt(np.mean(centered_t[:, 1] ** 2)))
            dom_rms = max(ax_rms_x, ax_rms_y)
            # Only test resonance against target axes carrying significant primary vibration
            # (prevents tiny residual camera shake on an orthogonal axis from flagging quiet anchors)
            if ax_rms_x >= 0.05 or (dom_rms > 0.0 and ax_rms_x >= 0.5 * dom_rms):
                tgt_filled[ti, :, 0] = _interpolate_invalid_for_spectral(t_cent[:, 0], vm_t)
            if ax_rms_y >= 0.05 or (dom_rms > 0.0 and ax_rms_y >= 0.5 * dom_rms):
                tgt_filled[ti, :, 1] = _interpolate_invalid_for_spectral(t_cent[:, 1], vm_t)
    # Compare anchor motion against peak vibrating target RMS (not pooled mean) so adding
    # a target on a stiff collar, coupling, or nodal point never falsely flips a quiet anchor.
    tgt_rms = max(per_target_rms) if per_target_rms else 0.0
    if tgt_rms < 0.015:
        return []

    resonant_ids: list[str] = []
    for j in used_anchors:
        spec = ordered_specs[j]
        # Preserve multi-anchor UNKNOWN_DEPTH parallax diagnostics without mislabeling as CONTAMINATED_ANCHOR
        if n_used >= 2 and spec.plane_relation == "UNKNOWN_DEPTH":
            continue
        vm_j = valid_mask[j] & np.all(np.isfinite(disp_undist[j]), axis=1)
        if int(np.sum(vm_j)) < 24:
            continue
        anc_mean = np.mean(disp_undist[j, vm_j, :], axis=0)
        anc_cent = disp_undist[j] - anc_mean
        anc_rms = float(np.sqrt(np.mean(np.sum(anc_cent[vm_j] ** 2, axis=1))))
        if anc_rms < 0.025 or (anc_rms / max(tgt_rms, 1e-6)) < 0.20:
            continue
        anc_filled = np.column_stack(
            [
                _interpolate_invalid_for_spectral(anc_cent[:, 0], vm_j),
                _interpolate_invalid_for_spectral(anc_cent[:, 1], vm_j),
            ]
        )
        coh = _max_tonal_anchor_target_coherence(
            anc_filled, tgt_filled, timestamps_s, min_prom_db=10.0
        )
        if coh >= float(coherence_thresh):
            resonant_ids.append(spec.sensor_id)
    return resonant_ids


def _compute_loao_rmse(
    used_indices: list[int],
    ref_centers: np.ndarray,
    disp_undist: np.ndarray,
    valid_mask: np.ndarray,
    allow_homography: bool,
    *,
    model_tier: EgoMotionTier | None = None,
) -> float | None:
    """Compute Leave-One-Anchor-Out cross-validation RMSE across used anchors."""
    if len(used_indices) < 3:
        return None

    eff_tier = model_tier or ("TIER3_HOMOGRAPHY" if allow_homography else "TIER2_SIMILARITY")
    n_frames = disp_undist.shape[1]
    sq_errors: list[float] = []
    for k in range(n_frames):
        valid_u = [j for j in used_indices if valid_mask[j, k]]
        if len(valid_u) < 3:
            continue
        if eff_tier == "TIER3_HOMOGRAPHY" and len(valid_u) < 5:
            # Holding 1 out of < 5 anchors leaves < 4 training anchors; skip for 8-DOF homography LOAO
            continue
        for hold in valid_u:
            train = [j for j in valid_u if j != hold]
            if eff_tier == "TIER1_TRANSLATION":
                pred = np.mean(disp_undist[train, k, :], axis=0)
            else:
                pred = _predict_ego_motion_frame(
                    ref_centers[train],
                    disp_undist[train, k, :],
                    ref_centers[[hold]],
                    allow_homography=(eff_tier == "TIER3_HOMOGRAPHY" and len(train) >= 4),
                )[0]
            err = disp_undist[hold, k, :] - pred
            sq_errors.append(float(err[0] * err[0] + err[1] * err[1]))

    if not sq_errors:
        return None
    return float(np.sqrt(np.mean(sq_errors)))


def _select_parsimonious_tier(
    used_anchors: list[int],
    ref_centers: np.ndarray,
    disp_undist: np.ndarray,
    valid_mask: np.ndarray,
    *,
    min_rel_improvement: float = 0.15,
    min_abs_improvement_px: float = 0.005,
    allow_unvalidated_4pt_homography: bool = False,
) -> tuple[EgoMotionTier, float | None]:
    """Select the lowest-DOF ego-motion tier unless a higher-DOF model improves LOAO RMSE cleanly."""
    n_used = len(used_anchors)
    if n_used == 0:
        return "NONE", None
    if n_used == 1:
        return "TIER1_TRANSLATION", None
    non_collinear = _is_non_collinear_points(ref_centers[used_anchors])
    if n_used < 4 or not non_collinear:
        loao_2 = _compute_loao_rmse(
            used_anchors, ref_centers, disp_undist, valid_mask, allow_homography=False, model_tier="TIER2_SIMILARITY"
        )
        return "TIER2_SIMILARITY", loao_2

    rmse_t1 = _compute_loao_rmse(
        used_anchors, ref_centers, disp_undist, valid_mask, allow_homography=False, model_tier="TIER1_TRANSLATION"
    )
    rmse_t2 = _compute_loao_rmse(
        used_anchors, ref_centers, disp_undist, valid_mask, allow_homography=False, model_tier="TIER2_SIMILARITY"
    )
    if rmse_t1 is None or rmse_t2 is None:
        return "TIER2_SIMILARITY", rmse_t2

    def _beats(cand: float, base: float) -> bool:
        return (base - cand) >= float(min_abs_improvement_px) and cand <= (1.0 - float(min_rel_improvement)) * base

    selected: EgoMotionTier = "TIER1_TRANSLATION"
    best_rmse = rmse_t1

    if _beats(rmse_t2, rmse_t1):
        selected = "TIER2_SIMILARITY"
        best_rmse = rmse_t2
        if n_used == 4 and allow_unvalidated_4pt_homography:
            # Caller explicitly opted into unvalidated 4-point 8-DOF homography without LOAO homography residual
            return "TIER3_HOMOGRAPHY", rmse_t2

    if n_used >= 5:
        rmse_t3 = _compute_loao_rmse(
            used_anchors, ref_centers, disp_undist, valid_mask, allow_homography=True, model_tier="TIER3_HOMOGRAPHY"
        )
        if rmse_t3 is not None and _beats(rmse_t3, best_rmse):
            return "TIER3_HOMOGRAPHY", rmse_t3

    return selected, best_rmse


def _estimate_rotational_vs_translational(
    rot_pool: Sequence[int],
    ref_centers: np.ndarray,
    disp_undist: np.ndarray,
    valid_mask: np.ndarray,
    n_frames: int,
) -> tuple[float, float, float, bool]:
    """Decompose multi-anchor rigid displacements into in-plane roll vs frame-center translation."""
    if len(rot_pool) < 2 or n_frames < 4 or len(ref_centers) == 0:
        return 0.0, 0.0, 0.0, False

    c_frame = 0.5 * (np.min(ref_centers, axis=0) + np.max(ref_centers, axis=0))
    thetas_rad: list[float] = []
    t_centers: list[np.ndarray] = []
    edge_disps: list[float] = []

    pool_list = list(rot_pool)
    min_req_frames = max(3, int(math.ceil(0.08 * n_frames)))

    for k in range(n_frames):
        valid_u = [
            j
            for j in pool_list
            if valid_mask[j, k] and bool(np.all(np.isfinite(disp_undist[j, k])))
        ]
        if len(valid_u) < 2:
            continue
        pts_ref = ref_centers[valid_u]
        mean_ref = np.mean(pts_ref, axis=0)
        p_rel = pts_ref - mean_ref
        radii = np.hypot(p_rel[:, 0], p_rel[:, 1])
        half_span = float(np.max(radii))
        if half_span < 15.0:
            continue
        cur_pts = pts_ref + disp_undist[valid_u, k, :]
        mean_disp = np.mean(disp_undist[valid_u, k, :], axis=0)
        q_rel = (cur_pts - mean_ref) - mean_disp
        # 2D Kabsch rotation angle from exterior curl vs radial dot product
        curl = float(np.sum(p_rel[:, 0] * q_rel[:, 1] - p_rel[:, 1] * q_rel[:, 0]))
        dot_val = float(np.sum(p_rel[:, 0] * q_rel[:, 0] + p_rel[:, 1] * q_rel[:, 1]))
        theta = math.atan2(curl, dot_val)
        c_t = math.cos(theta)
        s_t = math.sin(theta)
        d_c = c_frame - mean_ref
        rot_dc = np.array(
            [(c_t - 1.0) * d_c[0] - s_t * d_c[1], s_t * d_c[0] + (c_t - 1.0) * d_c[1]],
            dtype=np.float64,
        )
        t_center = mean_disp + rot_dc
        thetas_rad.append(theta)
        t_centers.append(t_center)
        edge_disps.append(s_t * max(half_span, 60.0))

    if len(thetas_rad) < min_req_frames:
        return 0.0, 0.0, 0.0, False

    th_arr = np.asarray(thetas_rad, dtype=np.float64)
    th_deg = np.degrees(th_arr - np.mean(th_arr))
    roll_deg_rms = float(np.sqrt(np.mean(th_deg ** 2)))

    tc_arr = np.asarray(t_centers, dtype=np.float64)
    tc_centered = tc_arr - np.mean(tc_arr, axis=0)
    trans_rms_px = float(np.sqrt(np.mean(np.sum(tc_centered ** 2, axis=1))))

    ed_arr = np.asarray(edge_disps, dtype=np.float64)
    rot_edge_rms_px = float(np.sqrt(np.mean((ed_arr - np.mean(ed_arr)) ** 2)))

    is_rot_instab = bool(roll_deg_rms >= 0.25 and rot_edge_rms_px >= 0.25)
    return roll_deg_rms, trans_rms_px, rot_edge_rms_px, is_rot_instab


def compensate_ego_motion(
    timeseries: VirtualSensorTimeSeries,
    sensors: Sequence[VirtualSensorSpec],
    *,
    calibration: CameraCalibration | None = None,
    contamination_coherence_thresh: float = 0.5,
    contamination_disagreement_ratio: float = 2.0,
    min_valid_fraction: float = 0.5,
    allow_unvalidated_4pt_homography: bool = False,
) -> EgoMotionResult:
    """Compensate camera ego-motion across target virtual sensors using static anchors."""
    spec_by_id = {s.sensor_id: s for s in sensors}
    ordered_specs: list[VirtualSensorSpec] = []
    for sid in timeseries.sensor_ids:
        if sid not in spec_by_id:
            raise ValueError(f"Sensor '{sid}' from timeseries missing in sensors sequence")
        ordered_specs.append(spec_by_id[sid])

    n_sensors, n_frames, _ = timeseries.raw_px.shape
    raw_f64 = np.asarray(timeseries.raw_px, dtype=np.float64)
    valid_mask = np.asarray(timeseries.valid_mask, dtype=bool)
    ref_centers_raw = np.asarray([s.ref_center_px for s in ordered_specs], dtype=np.float64)

    # Undistort sensor centers and frame displacements once via cv2.undistortPoints(..., P=K)
    has_intrinsics = (
        calibration is not None
        and calibration.camera_matrix_k is not None
        and calibration.dist_coeffs is not None
    )
    if has_intrinsics:
        ref_centers = undistort_points_px(ref_centers_raw, calibration)
        disp_undist = np.full_like(raw_f64, np.nan)
        for m in range(n_sensors):
            m_valid = valid_mask[m] & np.all(np.isfinite(raw_f64[m]), axis=1)
            if np.any(m_valid):
                abs_pts = ref_centers_raw[m][None, :] + raw_f64[m, m_valid, :]
                undist_abs = undistort_points_px(abs_pts, calibration)
                disp_undist[m, m_valid, :] = undist_abs - ref_centers[m][None, :]
    else:
        ref_centers = ref_centers_raw.copy()
        disp_undist = raw_f64.copy()

    target_indices = [i for i, s in enumerate(ordered_specs) if s.role == "TARGET"]
    anchor_indices = [i for i, s in enumerate(ordered_specs) if s.role == "STATIC_ANCHOR"]

    # Keep only 2D-capable static anchors meeting minimum valid frame coverage
    active_anchors: list[int] = []
    for i in anchor_indices:
        valid_frac = float(np.mean(valid_mask[i])) if n_frames > 0 else 0.0
        if timeseries.dof_mode[i] == "2D_FULL" and valid_frac >= float(min_valid_fraction):
            active_anchors.append(i)

    used_anchors, contaminated_ids = _detect_contaminated_anchors(
        active_anchors,
        timeseries.sensor_ids,
        ref_centers,
        disp_undist,
        valid_mask,
        target_indices,
        np.asarray(timeseries.timestamps_s, dtype=np.float64),
        coherence_thresh=contamination_coherence_thresh,
        disagreement_ratio=contamination_disagreement_ratio,
    )

    n_used = len(used_anchors)
    tier_used, loao_rmse_px = _select_parsimonious_tier(
        used_anchors,
        ref_centers,
        disp_undist,
        valid_mask,
        allow_unvalidated_4pt_homography=allow_unvalidated_4pt_homography,
    )

    allow_homography = tier_used == "TIER3_HOMOGRAPHY"
    n_targets = len(target_indices)
    compensated = np.full((n_targets, n_frames, 2), np.nan, dtype=np.float64)
    ego_pred = np.full((n_targets, n_frames, 2), np.nan, dtype=np.float64)

    target_axis_units: list[np.ndarray | None] = []
    for t_idx in target_indices:
        sp = ordered_specs[t_idx]
        if sp.dof_mode == "1D_DIRECTIONAL" and sp.valid_axis_unit is not None:
            ax = np.asarray(sp.valid_axis_unit, dtype=np.float64)
            nrm = float(np.linalg.norm(ax))
            target_axis_units.append(ax / nrm if nrm > 1e-9 else None)
        else:
            target_axis_units.append(None)

    if n_targets > 0:
        tgt_refs = ref_centers[target_indices]
        for k in range(n_frames):
            if n_used == 0:
                pred_k = np.zeros((n_targets, 2), dtype=np.float64)
                valid_ego = True
            else:
                valid_u = [j for j in used_anchors if valid_mask[j, k]]
                if not valid_u:
                    valid_ego = False
                    pred_k = np.full((n_targets, 2), np.nan, dtype=np.float64)
                elif tier_used == "TIER1_TRANSLATION":
                    valid_ego = True
                    mean_shift = np.mean(disp_undist[valid_u, k, :], axis=0)
                    pred_k = np.tile(mean_shift, (n_targets, 1))
                else:
                    valid_ego = True
                    pred_k = _predict_ego_motion_frame(
                        ref_centers[valid_u],
                        disp_undist[valid_u, k, :],
                        tgt_refs,
                        allow_homography=allow_homography,
                    )

            for ti, t_idx in enumerate(target_indices):
                if valid_ego and valid_mask[t_idx, k] and np.all(np.isfinite(disp_undist[t_idx, k])):
                    ego_pred[ti, k, :] = pred_k[ti]
                    e1 = target_axis_units[ti]
                    if e1 is not None:
                        # Project along the observable 1D normal so unobservable -ego_perp never leaks in
                        comp_s = float(np.dot(disp_undist[t_idx, k, :] - pred_k[ti], e1))
                        compensated[ti, k, :] = comp_s * e1
                    else:
                        compensated[ti, k, :] = disp_undist[t_idx, k, :] - pred_k[ti]

    # Anchor RMS magnitude across used anchors and valid frames (demeaned so static frame-0 offset does not trigger shake gates)
    if n_used > 0:
        anc_sq: list[float] = []
        for j in used_anchors:
            vm = valid_mask[j] & np.all(np.isfinite(disp_undist[j]), axis=1)
            if np.any(vm):
                centered_a = disp_undist[j, vm, :] - np.mean(disp_undist[j, vm, :], axis=0)
                anc_sq.extend(np.sum(centered_a ** 2, axis=1).tolist())
        anchor_rms_px = float(np.sqrt(np.mean(anc_sq))) if anc_sq else 0.0
    else:
        anchor_rms_px = 0.0

    # Target compensated RMS (demean per target so static offset doesn't mask vibration/noise)
    tgt_comp_rms: float | None = None
    if n_targets > 0:
        tgt_sq: list[float] = []
        for ti in range(n_targets):
            vm = np.all(np.isfinite(compensated[ti]), axis=1)
            if np.any(vm):
                centered = compensated[ti, vm, :] - np.mean(compensated[ti, vm, :], axis=0)
                tgt_sq.extend(np.sum(centered ** 2, axis=1).tolist())
        if tgt_sq:
            tgt_comp_rms = float(np.sqrt(np.mean(tgt_sq)))

    # Linear explained variance R^2 between ego_predicted and compensated residuals (catches far-wall parallax)
    ego_residual_r2: float | None = None
    shake_gate = 0.05
    if (
        n_targets > 0
        and anchor_rms_px > shake_gate
        and tgt_comp_rms is not None
        and tgt_comp_rms > shake_gate
    ):
        max_r2 = 0.0
        for ti in range(n_targets):
            e1 = target_axis_units[ti]
            if e1 is not None:
                vm_1d = np.all(np.isfinite(ego_pred[ti]), axis=1) & np.all(
                    np.isfinite(compensated[ti]), axis=1
                )
                if int(np.sum(vm_1d)) < 4:
                    continue
                e_vals = ego_pred[ti, vm_1d, :] @ e1
                c_vals = compensated[ti, vm_1d, :] @ e1
                if float(np.std(e_vals)) <= 0.5 * shake_gate or float(np.std(c_vals)) <= 0.5 * shake_gate:
                    continue
                corr = float(np.corrcoef(e_vals, c_vals)[0, 1])
                if math.isfinite(corr):
                    max_r2 = max(max_r2, corr * corr)
                continue

            for axis in (0, 1):
                vm_ax = np.isfinite(ego_pred[ti, :, axis]) & np.isfinite(compensated[ti, :, axis])
                if int(np.sum(vm_ax)) < 4:
                    continue
                e_vals = ego_pred[ti, vm_ax, axis]
                c_vals = compensated[ti, vm_ax, axis]
                if float(np.std(e_vals)) <= 0.5 * shake_gate or float(np.std(c_vals)) <= 0.5 * shake_gate:
                    continue
                corr = float(np.corrcoef(e_vals, c_vals)[0, 1])
                if math.isfinite(corr):
                    max_r2 = max(max_r2, corr * corr)
        ego_residual_r2 = max_r2

    resonant_used_ids = _detect_resonant_used_anchors(
        used_anchors,
        ordered_specs,
        disp_undist,
        valid_mask,
        compensated,
        np.asarray(timeseries.timestamps_s, dtype=np.float64),
        coherence_thresh=contamination_coherence_thresh,
    )
    all_contaminated_ids = list(contaminated_ids)
    for rsid in resonant_used_ids:
        if rsid not in all_contaminated_ids:
            all_contaminated_ids.append(rsid)

    used_specs = [ordered_specs[j] for j in used_anchors]
    parallax = assess_parallax(
        used_specs,
        anchor_rms_px=anchor_rms_px,
        target_compensated_rms_px=tgt_comp_rms,
        ego_residual_r2=ego_residual_r2,
        shake_threshold_px=shake_gate,
        resonant_anchor_ids=resonant_used_ids,
    )

    # Estimate rotational roll vs frame-center translation across multi-anchor displacements
    if len(used_anchors) >= 2:
        rot_pool = used_anchors
    elif len(active_anchors) >= 2:
        rot_pool = active_anchors
    else:
        rot_pool = [i for i in anchor_indices if timeseries.dof_mode[i] == "2D_FULL"]
    roll_deg_rms, trans_rms_px, rot_edge_rms_px, is_rot_instab = _estimate_rotational_vs_translational(
        rot_pool,
        ref_centers,
        disp_undist,
        valid_mask,
        n_frames,
    )

    return EgoMotionResult(
        tier_used=tier_used,
        compensated_px=compensated,
        ego_predicted_px=ego_pred,
        anchor_rms_px=anchor_rms_px,
        loao_rmse_px=loao_rmse_px,
        contaminated_anchor_ids=all_contaminated_ids,
        used_anchor_ids=[ordered_specs[j].sensor_id for j in used_anchors],
        parallax_assessment=parallax,
        anchor_roll_deg_rms=roll_deg_rms,
        anchor_translation_rms_px=trans_rms_px,
        rotational_edge_disp_rms_px=rot_edge_rms_px,
        is_rotational_instability=is_rot_instab,
    )
