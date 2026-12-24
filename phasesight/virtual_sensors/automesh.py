"""Physics-based automatic virtual sensor mesh proposal with adaptive subset sizing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import cv2
import numpy as np

from phasesight.tracker import to_gray_float
from phasesight.virtual_sensors.models import VirtualSensorSpec
from phasesight.virtual_sensors.selector import (
    TEXTURE_ICGN_2D,
    TEXTURE_REJECTED_LOW_TEXTURE,
    TEXTURE_REJECTED_SATURATED,
    TextureScore,
    score_patch_texture,
)


@dataclass(frozen=True)
class ProposedSensorCandidate:
    """Single AutoMesh target or anchor candidate with adaptive subset and texture metrics."""

    spec: VirtualSensorSpec
    texture_score: TextureScore
    chosen_subset_size: int
    blur_laplacian_var: float
    estimated_crlb_px: float
    preview_rms_px: float | None
    requires_user_confirmation: bool
    selection_rationale: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate proposal to JSON-safe dictionary."""
        return {
            "spec": self.spec.to_dict(),
            "texture_score": self.texture_score.to_dict(),
            "chosen_subset_size": int(self.chosen_subset_size),
            "blur_laplacian_var": float(self.blur_laplacian_var),
            "estimated_crlb_px": float(self.estimated_crlb_px),
            "preview_rms_px": float(self.preview_rms_px) if self.preview_rms_px is not None else None,
            "requires_user_confirmation": bool(self.requires_user_confirmation),
            "selection_rationale": self.selection_rationale,
        }


@dataclass(frozen=True)
class AutoMeshProposal:
    """Complete spatially distributed target and anchor AutoMesh recommendation."""

    frame_width: int
    frame_height: int
    targets: list[ProposedSensorCandidate]
    anchors: list[ProposedSensorCandidate]
    rejected_count: int
    evaluated_grid_count: int
    preview_frames_used: int
    summary_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize AutoMeshProposal to JSON, including flat VirtualSensorSpec list."""
        all_specs = [c.spec.to_dict() for c in self.targets] + [c.spec.to_dict() for c in self.anchors]
        return {
            "frame_width": int(self.frame_width),
            "frame_height": int(self.frame_height),
            "targets": [t.to_dict() for t in self.targets],
            "anchors": [a.to_dict() for a in self.anchors],
            "sensors": all_specs,
            "rejected_count": int(self.rejected_count),
            "evaluated_grid_count": int(self.evaluated_grid_count),
            "preview_frames_used": int(self.preview_frames_used),
            "summary_notes": list(self.summary_notes),
        }


def _rect_sum(int_img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    return float(int_img[y1, x1] - int_img[y0, x1] - int_img[y1, x0] + int_img[y0, x0])


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 2) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + pad <= bx
        or bx + bw + pad <= ax
        or ay + ah + pad <= by
        or by + bh + pad <= ay
    )


def _compute_consensus_ego_xy(
    disps: np.ndarray,
    ego_pool: Sequence[int],
    n_eval: int,
    *,
    consensus_radius_px: float = 0.045,
) -> np.ndarray:
    """Estimate common-mode rigid camera translation per frame from global scene consensus."""
    ego_xy = np.zeros((n_eval, 2), dtype=np.float64)
    if not ego_pool or n_eval < 2:
        return ego_xy
    cluster_fracs: list[float] = []
    for ti in range(1, n_eval):
        pts_k = disps[list(ego_pool), ti, :]
        fin_k = np.all(np.isfinite(pts_k), axis=1)
        fin_pts = pts_k[fin_k]
        m = len(fin_pts)
        if m < 3:
            continue
        diffs = fin_pts[:, None, :] - fin_pts[None, :, :]
        dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
        within = dists <= consensus_radius_px
        counts = np.sum(within, axis=1).astype(np.float64)
        norms = np.hypot(fin_pts[:, 0], fin_pts[:, 1])
        best_idx = int(np.argmax(counts - 1e-4 * norms))
        frac = float(counts[best_idx]) / float(m)
        cluster_fracs.append(frac)
        min_cluster = max(3, int(math.ceil(0.30 * m)))
        if int(counts[best_idx]) >= min_cluster:
            ego_xy[ti] = np.median(fin_pts[within[best_idx]], axis=0)
        else:
            ego_xy[ti] = np.median(fin_pts, axis=0)

    # Only subtract global camera shake when the scene exhibits genuine rigid camera motion
    # across a substantial consensus of background points; otherwise keep ego=0 so flexing
    # structures cannot masquerade as stationary anchors by canceling their own average motion.
    ego_rms = float(np.sqrt(np.mean(np.sum(ego_xy[1:] ** 2, axis=1))))
    med_frac = float(np.median(cluster_fracs)) if cluster_fracs else 0.0
    if ego_rms < 0.06 or med_frac < 0.40:
        return np.zeros((n_eval, 2), dtype=np.float64)
    return ego_xy


def _compute_preview_motion_and_quality(
    preview_u8: Sequence[np.ndarray],
    bboxes_xywh: Sequence[tuple[int, int, int, int]],
    scores: Sequence[TextureScore],
    *,
    border_fracs: Sequence[float] | None = None,
    search_pad_px: int = 8,
    min_zncc: float = 0.70,
    max_eval_frames: int = 20,
) -> tuple[
    list[float | None],
    list[float | None],
    list[float | None],
    list[float],
    list[float],
]:
    """Measure demeaned (raw_rms, ego_rel_rms, ego_temp_diff_norm, valid_frac, mean_zncc) across preview frames."""
    n_cands = len(bboxes_xywh)
    n_total = len(preview_u8)
    if n_total < 2 or n_cands == 0:
        return [None] * n_cands, [None] * n_cands, [None] * n_cands, [1.0] * n_cands, [1.0] * n_cands

    # Subsample up to max_eval_frames evenly across preview burst for brisk sub-100ms preview
    if n_total > max_eval_frames:
        frame_indices = np.unique(np.linspace(0, n_total - 1, max_eval_frames, dtype=int)).tolist()
    else:
        frame_indices = list(range(n_total))
    if frame_indices[0] != 0:
        frame_indices.insert(0, 0)

    n_eval = len(frame_indices)
    ref_gray = preview_u8[0]
    h_img, w_img = int(ref_gray.shape[0]), int(ref_gray.shape[1])

    disps = np.full((n_cands, n_eval, 2), np.nan, dtype=np.float64)
    znccs = np.full((n_cands, n_eval), np.nan, dtype=np.float64)
    disps[:, 0, :] = 0.0
    znccs[:, 0] = 1.0
    templates = [ref_gray[y : y + h, x : x + w] for (x, y, w, h) in bboxes_xywh]

    for ti, f_idx in enumerate(frame_indices[1:], start=1):
        cur = preview_u8[f_idx]
        for ci, ((x0, y0, bw, bh), tmpl, sc) in enumerate(zip(bboxes_xywh, templates, scores)):
            sx0 = max(0, x0 - search_pad_px)
            sy0 = max(0, y0 - search_pad_px)
            sx1 = min(w_img, x0 + bw + search_pad_px)
            sy1 = min(h_img, y0 + bh + search_pad_px)
            search = cur[sy0:sy1, sx0:sx1]
            if search.shape[0] <= bh or search.shape[1] <= bw:
                continue
            res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if math.isfinite(max_val):
                znccs[ci, ti] = float(max_val)
            if not math.isfinite(max_val) or max_val < min_zncc:
                continue
            ix, iy = int(max_loc[0]), int(max_loc[1])
            subx = 0.0
            suby = 0.0
            if 0 < ix < res.shape[1] - 1:
                denom_x = float(res[iy, ix - 1]) - 2.0 * float(res[iy, ix]) + float(res[iy, ix + 1])
                if denom_x < -1e-9:
                    subx = max(-0.5, min(0.5, 0.5 * (float(res[iy, ix - 1]) - float(res[iy, ix + 1])) / denom_x))
            if 0 < iy < res.shape[0] - 1:
                denom_y = float(res[iy - 1, ix]) - 2.0 * float(res[iy, ix]) + float(res[iy + 1, ix])
                if denom_y < -1e-9:
                    suby = max(-0.5, min(0.5, 0.5 * (float(res[iy - 1, ix]) - float(res[iy + 1, ix])) / denom_y))

            dx = float(sx0 + ix + subx - x0)
            dy = float(sy0 + iy + suby - y0)
            if sc.dof_mode == "1D_DIRECTIONAL" and sc.e1 is not None:
                # Project displacement onto gradient axis to suppress flat-contour tangential drift
                ux, uy = float(sc.e1[0]), float(sc.e1[1])
                proj = dx * ux + dy * uy
                dx, dy = proj * ux, proj * uy
            disps[ci, ti, 0] = dx
            disps[ci, ti, 1] = dy

    # Robust consensus mode ego-motion estimation; prefer peripheral 2D patches when available
    # so a large high-contrast central machine cannot hijack stationary background consensus.
    full2d_idx = [ci for ci, sc in enumerate(scores) if sc.dof_mode == "2D_FULL"]
    if border_fracs is not None and len(border_fracs) == len(scores):
        periph_2d = [ci for ci in full2d_idx if float(border_fracs[ci]) <= 0.22]
        if len(periph_2d) >= 8:
            full2d_idx = periph_2d
    ego_pool = full2d_idx if len(full2d_idx) >= 3 else list(range(n_cands))
    ego_xy = _compute_consensus_ego_xy(disps, ego_pool, n_eval)

    rel_disps = disps - ego_xy[None, :, :]

    # Compute ego-compensated temporal frame difference energy normalized by patch contrast
    ref_f32 = ref_gray.astype(np.float32)
    ref_zm_list: list[np.ndarray] = []
    ref_std_list: list[float] = []
    for x0, y0, bw, bh in bboxes_xywh:
        p0 = ref_f32[y0 : y0 + bh, x0 : x0 + bw]
        p0_zm = p0 - float(np.mean(p0))
        ref_zm_list.append(p0_zm)
        ref_std_list.append(max(float(np.std(p0_zm)), 8.0))

    diff_traces = np.full((n_cands, max(1, n_eval - 1)), np.nan, dtype=np.float64)
    for ti, f_idx in enumerate(frame_indices[1:], start=0):
        cur_f32 = preview_u8[f_idx].astype(np.float32)
        ex, ey = float(ego_xy[ti + 1, 0]), float(ego_xy[ti + 1, 1])
        for ci, (x0, y0, bw, bh) in enumerate(bboxes_xywh):
            cx_e = float(x0) + 0.5 * float(bw - 1) + ex
            cy_e = float(y0) + 0.5 * float(bh - 1) + ey
            patch_t = cv2.getRectSubPix(cur_f32, (int(bw), int(bh)), (cx_e, cy_e))
            if patch_t is None or patch_t.shape != (bh, bw):
                continue
            pt_zm = patch_t - float(np.mean(patch_t))
            rmse = float(np.sqrt(np.mean((pt_zm - ref_zm_list[ci]) ** 2)))
            diff_traces[ci, ti] = rmse / ref_std_list[ci]

    def _calc_rms(trace_2d: np.ndarray, valid_mask: np.ndarray, sc: TextureScore) -> float:
        pts = trace_2d[valid_mask]
        centered = pts - np.mean(pts, axis=0)
        if sc.dof_mode == "1D_DIRECTIONAL" and sc.e1 is not None:
            e1 = np.asarray(sc.e1, dtype=np.float64)
            proj = centered @ e1
            return float(np.sqrt(np.mean(proj * proj)))
        return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))

    raw_rms_list: list[float | None] = []
    rel_rms_list: list[float | None] = []
    temp_diff_list: list[float | None] = []
    valid_frac_list: list[float] = []
    mean_zncc_list: list[float] = []
    min_req = max(2, int(math.ceil(0.80 * n_eval)))
    for i in range(n_cands):
        valid = np.all(np.isfinite(disps[i]), axis=1)
        valid_frac = float(np.sum(valid)) / float(max(1, n_eval))
        z_fin = znccs[i, np.isfinite(znccs[i])]
        mean_z = float(np.mean(z_fin)) if len(z_fin) > 0 else 0.0
        valid_frac_list.append(valid_frac)
        mean_zncc_list.append(mean_z)
        if int(np.sum(valid)) < min_req:
            raw_rms_list.append(None)
            rel_rms_list.append(None)
            temp_diff_list.append(None)
            continue
        sc = scores[i]
        raw_rms_list.append(_calc_rms(disps[i], valid, sc))
        rel_rms_list.append(_calc_rms(rel_disps[i], valid, sc))
        dt_fin = diff_traces[i, np.isfinite(diff_traces[i])]
        temp_diff_list.append(float(np.median(dt_fin)) if len(dt_fin) > 0 else None)
    return raw_rms_list, rel_rms_list, temp_diff_list, valid_frac_list, mean_zncc_list


def _compute_preview_motion_and_diff(
    preview_u8: Sequence[np.ndarray],
    bboxes_xywh: Sequence[tuple[int, int, int, int]],
    scores: Sequence[TextureScore],
    *,
    search_pad_px: int = 8,
    min_zncc: float = 0.70,
    max_eval_frames: int = 20,
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Measure demeaned (raw_rms, ego_rel_rms, ego_temp_diff_norm) per candidate across preview frames."""
    raw_l, rel_l, td_l, _, _ = _compute_preview_motion_and_quality(
        preview_u8,
        bboxes_xywh,
        scores,
        search_pad_px=search_pad_px,
        min_zncc=min_zncc,
        max_eval_frames=max_eval_frames,
    )
    return raw_l, rel_l, td_l


def _compute_preview_motion_rms(
    preview_u8: Sequence[np.ndarray],
    bboxes_xywh: Sequence[tuple[int, int, int, int]],
    scores: Sequence[TextureScore],
    *,
    search_pad_px: int = 8,
    min_zncc: float = 0.70,
    max_eval_frames: int = 20,
) -> tuple[list[float | None], list[float | None]]:
    """Measure demeaned (raw_rms, ego_rel_rms) per candidate using exact-subset local ZNCC."""
    raw_l, rel_l, _ = _compute_preview_motion_and_diff(
        preview_u8,
        bboxes_xywh,
        scores,
        search_pad_px=search_pad_px,
        min_zncc=min_zncc,
        max_eval_frames=max_eval_frames,
    )
    return raw_l, rel_l


def propose_virtual_sensor_mesh(
    frames_gray: Sequence[np.ndarray],
    max_targets: int = 12,
    max_anchors: int = 4,
    min_spacing_px: int | None = None,
    candidate_subset_sizes: tuple[int, ...] = (21, 31, 45),
    *,
    sigma_intensity: float = 1.5,
    crlb_target_px: float = 0.012,
    asset_id: str = "automesh_asset",
    preview_frame_limit: int = 30,
    motion_threshold_px: float = 0.02,
    target_y_range_norm: tuple[float, float] | None = None,
    target_x_ranges_norm: Sequence[tuple[float, float]] | None = None,
    force_radial_axis: tuple[float, float] | None = None,
    anchor_y_exclude_range_norm: tuple[float, float] | None = None,
) -> AutoMeshProposal:
    """Propose spatially distributed targets and static anchors with adaptive subset sizing.

    Scans frame 0 with normalized Scharr structure tensors and Laplacian blur scoring, selects
    the smallest subset size in `candidate_subset_sizes` meeting the Cramér-Rao tracking noise
    floor, separates vibrating interior targets from low-motion peripheral anchors over a short
    preview burst, and spreads placements using greedy farthest-point spatial coverage.
    """
    if not frames_gray:
        raise ValueError("propose_virtual_sensor_mesh requires at least one frame")
    if int(max_targets) < 1:
        raise ValueError(f"max_targets must be >= 1, got {max_targets}")
    if int(max_anchors) < 0:
        raise ValueError(f"max_anchors must be >= 0, got {max_anchors}")

    sizes = tuple(sorted({int(s) for s in candidate_subset_sizes if int(s) >= 7}))
    if not sizes:
        raise ValueError("candidate_subset_sizes must contain integers >= 7")

    native_f0_f32 = to_gray_float(frames_gray[0])
    orig_h, orig_w = int(native_f0_f32.shape[0]), int(native_f0_f32.shape[1])
    if orig_w < sizes[0] or orig_h < sizes[0]:
        raise ValueError(
            f"Frame {orig_w}x{orig_h} is smaller than minimum subset size {sizes[0]}"
        )

    # Cap AutoMesh working grid & preview resolution for >1280px frames (1080p/4K) to stay lean on RAM,
    # while keeping <=1280px curated hardware benchmarks bit-for-bit identical and rescaling boxes back cleanly.
    max_work_dim = 960
    if max(orig_w, orig_h) > 1280:
        work_scale = float(max_work_dim) / float(max(orig_w, orig_h))
        work_w = max(sizes[0] + 8, int(round(orig_w * work_scale)))
        work_h = max(sizes[0] + 8, int(round(orig_h * work_scale)))
        work_scale_x = float(work_w) / float(orig_w)
        work_scale_y = float(work_h) / float(orig_h)
        f0_f32 = cv2.resize(native_f0_f32, (work_w, work_h), interpolation=cv2.INTER_AREA)
        h_img, w_img = work_h, work_w
        valid_sizes_native = tuple(s for s in sizes if s <= orig_w and s <= orig_h)
        work_sizes_set = {
            max(11, min(w_img - 4, h_img - 4, (int(round(s * work_scale)) | 1)))
            for s in valid_sizes_native
        }
        valid_sizes = tuple(sorted(work_sizes_set))
    else:
        work_scale = 1.0
        work_scale_x = 1.0
        work_scale_y = 1.0
        f0_f32 = native_f0_f32
        h_img, w_img = orig_h, orig_w
        valid_sizes_native = tuple(s for s in sizes if s <= w_img and s <= h_img)
        valid_sizes = valid_sizes_native

    eff_spacing = (
        max(12, int(round(int(min_spacing_px) * work_scale)))
        if min_spacing_px is not None
        else max(valid_sizes[-1], int(round(0.08 * min(w_img, h_img))))
    )
    eff_spacing = max(12, eff_spacing)

    # Precompute image-wide gradient/Laplacian/saturation integrals once for fast O(1) subset scoring
    ix = cv2.Scharr(f0_f32, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    iy = cv2.Scharr(f0_f32, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    lap = cv2.Laplacian(f0_f32, cv2.CV_32F, ksize=3)
    sat = ((f0_f32 <= 2.0) | (f0_f32 >= 253.0)).astype(np.float32)

    int_ix2 = cv2.integral(ix * ix)
    int_ixy = cv2.integral(ix * iy)
    int_iy2 = cv2.integral(iy * iy)
    int_lap = cv2.integral(lap)
    int_lap2 = cv2.integral(lap * lap)
    int_sat = cv2.integral(sat)
    del ix, iy, lap, sat

    border_pad = 12 if min(w_img, h_img) >= 160 else 2
    min_s = valid_sizes[0]
    step = max(8, min_s // 2)
    margin = min_s // 2 + 1 + border_pad
    xs_grid = range(margin, w_img - margin + 1, step)
    ys_grid = range(margin, h_img - margin + 1, step)

    raw_pool: list[dict[str, Any]] = []
    rejected_count = 0
    evaluated_grid_count = 0

    for cy in ys_grid:
        for cx in xs_grid:
            evaluated_grid_count += 1
            chosen_bbox: tuple[int, int, int, int] | None = None
            chosen_size: int | None = None
            chosen_lap_var = 0.0
            chosen_crlb = math.inf
            chosen_lambda2 = 0.0
            chosen_sssig = 0.0
            chosen_dof = "REJECTED"

            fallback_choice: tuple[tuple[int, int, int, int], int, float, float, float, float, str] | None = None

            for s in valid_sizes:
                x0 = max(border_pad, min(w_img - border_pad - s, int(cx - s // 2)))
                y0 = max(border_pad, min(h_img - border_pad - s, int(cy - s // 2)))
                if x0 < 0 or y0 < 0 or x0 + s > w_img or y0 + s > h_img:
                    continue
                x1, y1 = x0 + s, y0 + s
                n_tot = float(s * s)
                sat_frac = _rect_sum(int_sat, x0, y0, x1, y1) / n_tot
                if sat_frac > 0.10:
                    continue

                # Match selector.py interior [1:-1, 1:-1] gradient region
                ix0, iy0, ix1, iy1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
                n_int = float((ix1 - ix0) * (iy1 - iy0))
                if n_int <= 0.0:
                    continue
                m_xx = _rect_sum(int_ix2, ix0, iy0, ix1, iy1)
                m_xy = _rect_sum(int_ixy, ix0, iy0, ix1, iy1)
                m_yy = _rect_sum(int_iy2, ix0, iy0, ix1, iy1)

                tr = m_xx + m_yy
                diff = m_xx - m_yy
                disc = math.sqrt(max(0.0, diff * diff + 4.0 * m_xy * m_xy))
                l1 = max(0.0, 0.5 * (tr + disc))
                l2 = max(0.0, 0.5 * (tr - disc))
                sssig = l1 + l2
                kappa = l1 / (l2 + 1e-9)
                tau = max(2000.0, 2.5 * n_int)

                if l2 >= tau and kappa <= 10.0:
                    dof_est = "2D_FULL"
                    sssig_eff = max(l2, 0.5 * sssig)
                elif l1 >= tau:
                    dof_est = "1D_DIRECTIONAL"
                    sssig_eff = l1
                else:
                    continue

                crlb = float(sigma_intensity / math.sqrt(max(sssig_eff, 1e-9)))
                mean_l = _rect_sum(int_lap, x0, y0, x1, y1) / n_tot
                mean_l2 = _rect_sum(int_lap2, x0, y0, x1, y1) / n_tot
                lap_var = max(0.0, mean_l2 - mean_l * mean_l)

                cand_tuple = ((x0, y0, s, s), s, lap_var, crlb, l2, sssig, dof_est)
                if fallback_choice is None or crlb < fallback_choice[3]:
                    fallback_choice = cand_tuple
                if crlb <= float(crlb_target_px):
                    chosen_bbox, chosen_size, chosen_lap_var, chosen_crlb, chosen_lambda2, chosen_sssig, chosen_dof = (
                        cand_tuple
                    )
                    break

            if chosen_bbox is None and fallback_choice is not None:
                chosen_bbox, chosen_size, chosen_lap_var, chosen_crlb, chosen_lambda2, chosen_sssig, chosen_dof = (
                    fallback_choice
                )

            if chosen_bbox is None or chosen_size is None:
                rejected_count += 1
                continue

            # Heuristic pre-score for peak deduplication before exact score_patch_texture
            sharp_factor = math.log1p(chosen_lap_var)
            dof_bonus = 1.6 if chosen_dof == "2D_FULL" else 0.75
            raw_score = dof_bonus * sharp_factor * math.log1p(max(chosen_lambda2, chosen_sssig * 0.25))
            bx, by, bw, bh = chosen_bbox
            cx_b, cy_b = bx + bw / 2.0, by + bh / 2.0
            border_dist_b = min(cx_b, w_img - cx_b, cy_b, h_img - cy_b)
            border_frac_b = border_dist_b / max(float(min(w_img, h_img)), 1.0)
            raw_pool.append(
                {
                    "bbox": chosen_bbox,
                    "size": chosen_size,
                    "center": (cx_b, cy_b),
                    "border_frac": border_frac_b,
                    "lap_var": chosen_lap_var,
                    "crlb": chosen_crlb,
                    "pre_score": raw_score,
                }
            )

    # Free large integral maps before burst preview tracking to stay lean on constrained RAM
    del int_ix2, int_ixy, int_iy2, int_lap, int_lap2, int_sat

    # Spatial NMS culling with a guaranteed peripheral quota (prevents 1080p high-contrast
    # machinery in the frame center from starving static background anchor candidates).
    nms_radius = max(10.0, 0.55 * float(eff_spacing))
    raw_pool.sort(key=lambda d: d["pre_score"], reverse=True)
    culled_pool: list[dict[str, Any]] = []
    seen_cands: set[int] = set()

    def _try_accept_item(item: dict[str, Any]) -> bool:
        nonlocal rejected_count
        if id(item) in seen_cands:
            return False
        cx, cy = item["center"]
        if any(math.hypot(cx - prev["center"][0], cy - prev["center"][1]) < nms_radius for prev in culled_pool):
            return False
        x, y, bw, bh = item["bbox"]
        exact_score = score_patch_texture(f0_f32[y : y + bh, x : x + bw])
        if exact_score.dof_mode == "REJECTED":
            rejected_count += 1
            seen_cands.add(id(item))
            return False
        sssig_eff = (
            float(exact_score.lambda_1)
            if exact_score.dof_mode == "1D_DIRECTIONAL"
            else max(float(exact_score.lambda_2), 0.5 * float(exact_score.sssig))
        )
        exact_crlb = float(sigma_intensity / math.sqrt(max(sssig_eff, 1e-9)))
        item["texture_score"] = exact_score
        item["crlb"] = exact_crlb
        culled_pool.append(item)
        seen_cands.add(id(item))
        return True

    peripheral_quota = 56
    for item in raw_pool:
        if item["border_frac"] <= 0.22:
            _try_accept_item(item)
            if len(culled_pool) >= peripheral_quota:
                break

    for item in raw_pool:
        if len(culled_pool) >= 160:
            break
        _try_accept_item(item)

    del f0_f32

    # Preview burst motion estimation across first <= 30 frames (local exact-subset ZNCC + ego subtraction + diff energy)
    n_preview = min(int(preview_frame_limit), len(frames_gray))
    if work_scale < 1.0:
        preview_u8 = [
            cv2.resize(
                np.clip(to_gray_float(frames_gray[idx]), 0, 255).astype(np.uint8),
                (w_img, h_img),
                interpolation=cv2.INTER_AREA,
            )
            for idx in range(n_preview)
        ]
    else:
        preview_u8 = [
            np.clip(to_gray_float(frames_gray[idx]), 0, 255).astype(np.uint8)
            for idx in range(n_preview)
        ]
    raw_rms_list, rel_rms_list, temp_diff_list, valid_frac_list, mean_zncc_list = _compute_preview_motion_and_quality(
        preview_u8,
        [c["bbox"] for c in culled_pool],
        [c["texture_score"] for c in culled_pool],
        border_fracs=[c["border_frac"] for c in culled_pool],
    )
    for item, raw_val, rel_val, td_val, vf_val, zncc_val in zip(
        culled_pool, raw_rms_list, rel_rms_list, temp_diff_list, valid_frac_list, mean_zncc_list
    ):
        item["preview_rms"] = raw_val
        item["rel_rms"] = rel_val
        item["temp_diff"] = td_val
        item["tracked_ok"] = raw_val is not None
        item["preview_valid_frac"] = float(vf_val)
        item["preview_mean_zncc"] = float(zncc_val)
        item["stable_track"] = (n_preview < 2) or (
            raw_val is not None and float(vf_val) >= 0.85 and float(zncc_val) >= 0.85
        )
        cx, cy = item["center"]
        border_dist = min(cx, w_img - cx, cy, h_img - cy)
        item["border_frac"] = border_dist / max(float(min(w_img, h_img)), 1.0)

    # Separate genuinely differentially moving regions from stationary rigid background.
    # Target separation uses adaptive background floor; anchor selection strictly rejects vibrating regions
    # (never inflating anchor tolerance when an entire 2D surface vibrates).
    valid_rel_vals = [float(c["rel_rms"]) for c in culled_pool if c["rel_rms"] is not None]
    bg_noise_floor = float(np.percentile(valid_rel_vals, 35)) if valid_rel_vals else 0.0
    eff_motion_thresh = max(float(motion_threshold_px), 1.8 * bg_noise_floor)
    anchor_motion_ceiling = max(float(motion_threshold_px), 0.022)
    has_preview_motion = any(
        (c["rel_rms"] is not None and float(c["rel_rms"]) >= anchor_motion_ceiling)
        for c in culled_pool
    )

    # Build target candidate ordering (prefer active differential motion over dead/shaken background
    # and suppress spinning discs / non-rigid surfaces whose ZNCC or excursion breaks template lock)
    def _target_quality(item: dict[str, Any]) -> float:
        sc: TextureScore = item["texture_score"]
        rel_val = float(item["rel_rms"] if item["rel_rms"] is not None else 0.0)
        dof_w = 1.35 if sc.classification == TEXTURE_ICGN_2D else 0.90
        track_w = (
            1.0
            if (n_preview < 2 or item["stable_track"])
            else (0.45 if item["tracked_ok"] else 0.15)
        )
        spin_penalty = 0.25 if rel_val > 2.0 else 1.0
        sharp_w = math.log1p(item["lap_var"]) * (1.0 / max(item["crlb"], 1e-4)) ** 0.20
        motion_w = (
            (1.0 + 18.0 * min(rel_val, 1.0))
            if has_preview_motion
            else (0.85 + 0.5 * min(item["border_frac"] / 0.25, 1.0))
        )
        return dof_w * track_w * spin_penalty * sharp_w * motion_w

    target_eligible = [c for c in culled_pool if n_preview < 2 or c["tracked_ok"]] or list(culled_pool)
    if target_y_range_norm is not None and h_img > 0:
        y_lo, y_hi = float(target_y_range_norm[0]), float(target_y_range_norm[1])
        band_cands = [
            c for c in target_eligible if y_lo <= (float(c["center"][1]) / float(h_img)) <= y_hi
        ]
        if band_cands:
            target_eligible = band_cands
    if target_x_ranges_norm and w_img > 0:
        x_bands = [(float(lo), float(hi)) for lo, hi in target_x_ranges_norm]
        x_cands = [
            c
            for c in target_eligible
            if any(lo <= (float(c["center"][0]) / float(w_img)) <= hi for lo, hi in x_bands)
        ]
        if x_cands:
            target_eligible = x_cands
    if force_radial_axis is not None:
        # Rank candidates by radial (transverse) shaft bending rather than horizontal specular spin drift
        ax_u, ax_v = float(force_radial_axis[0]), float(force_radial_axis[1])
        norm_len = max(math.hypot(ax_u, ax_v), 1e-9)
        ax_u, ax_v = ax_u / norm_len, ax_v / norm_len
        for c in target_eligible:
            sc_orig: TextureScore = c["texture_score"]
            # Override orientation preference so subsequent tracker & RMS stay strictly radial
            c["radial_axis_unit"] = (ax_u, ax_v)
            _ = sc_orig
    if has_preview_motion:
        moving = [
            c
            for c in target_eligible
            if c["rel_rms"] is not None and float(c["rel_rms"]) >= eff_motion_thresh
        ]
        # Prefer stable oscillating spots (<= 2.0 px, high preview ZNCC) over spinning flywheels/edges
        moving_stable = [
            c
            for c in moving
            if c["stable_track"] and float(c["rel_rms"]) <= 2.0
        ]
        moving_pref = moving_stable if len(moving_stable) >= 2 else (
            [c for c in moving if c["stable_track"]] or moving
        )
        if moving_pref:
            # Prefer genuinely oscillating patches; only pad slightly with high-rel_rms interior fallbacks if sparse
            moving_ids = {id(c) for c in moving_pref}
            min_fallback_rel = 0.5 * eff_motion_thresh
            extra_interior = [
                c
                for c in target_eligible
                if id(c) not in moving_ids
                and c["border_frac"] >= 0.16
                and c["rel_rms"] is not None
                and float(c["rel_rms"]) >= min_fallback_rel
            ]
            target_eligible = moving_pref + extra_interior

    selected_targets_raw: list[dict[str, Any]] = []
    if target_eligible:
        best_first = max(target_eligible, key=_target_quality)
        selected_targets_raw.append(best_first)

        # For 1D horizontal shafts (force_radial_axis), stay on the same shaft edge as best_first
        # so farthest-point spacing never jumps 30-40 px down to the opposite edge / probe clamp.
        edge_pool = target_eligible
        if force_radial_axis is not None:
            ref_y = float(best_first["center"][1])
            same_edge = [c for c in target_eligible if abs(float(c["center"][1]) - ref_y) <= 16.0]
            if len(same_edge) >= min(int(max_targets), 3):
                edge_pool = same_edge
        elif int(max_anchors) > 0:
            # Reserve quiet outer-rim patches (border_frac <= 0.16 and rel_rms < anchor_motion_ceiling)
            # for static reference anchors so greedy target tiling never consumes all background anchors
            # (e.g. on pure camera-shake scenes like portable_camera_only).
            non_rim_or_moving = [
                c
                for c in edge_pool
                if float(c["border_frac"]) > 0.16
                or (c["rel_rms"] is not None and float(c["rel_rms"]) >= anchor_motion_ceiling)
            ]
            if len(non_rim_or_moving) >= 2:
                edge_pool = non_rim_or_moving
                if best_first not in edge_pool:
                    best_first = max(edge_pool, key=_target_quality)
                    selected_targets_raw = [best_first]

        # Greedy farthest-point spatial coverage optimization
        while len(selected_targets_raw) < int(max_targets):
            best_next: dict[str, Any] | None = None
            best_obj = -1.0
            for cand in edge_pool:
                if any(cand is prev for prev in selected_targets_raw):
                    continue
                if any(_boxes_overlap(cand["bbox"], prev["bbox"], pad=4) for prev in selected_targets_raw):
                    continue
                cx, cy = cand["center"]
                min_d = min(
                    math.hypot(cx - prev["center"][0], cy - prev["center"][1])
                    for prev in selected_targets_raw
                )
                if min_d < eff_spacing:
                    continue
                is_moving = cand["rel_rms"] is not None and float(cand["rel_rms"]) >= eff_motion_thresh
                pool_mult = 4.0 if (has_preview_motion and is_moving) else 1.0
                obj = pool_mult * min_d * (_target_quality(cand) ** 0.45)
                if obj > best_obj:
                    best_obj = obj
                    best_next = cand
            if best_next is None:
                break
            selected_targets_raw.append(best_next)

    # Select Static Anchors: strictly tracked 2D_FULL, non-overlapping with targets, lowest differential RMS,
    # and never trapped inside the interior bounding hull of a 2D distributed target mesh (e.g. a plate center).
    target_set_ids = {id(c) for c in selected_targets_raw}
    in_2d_target_interior = False
    t_min_x = t_max_x = t_min_y = t_max_y = 0.0
    if len(selected_targets_raw) >= 3:
        t_xs = [c["center"][0] for c in selected_targets_raw]
        t_ys = [c["center"][1] for c in selected_targets_raw]
        t_min_x, t_max_x = min(t_xs), max(t_xs)
        t_min_y, t_max_y = min(t_ys), max(t_ys)
        if (t_max_x - t_min_x) >= 60.0 and (t_max_y - t_min_y) >= 60.0:
            in_2d_target_interior = True

    def _inside_target_interior(item: dict[str, Any]) -> bool:
        if not in_2d_target_interior:
            return False
        cx, cy = item["center"]
        return (t_min_x + 8.0) <= cx <= (t_max_x - 8.0) and (t_min_y + 8.0) <= cy <= (t_max_y - 8.0)

    anchor_pool = [
        c
        for c in culled_pool
        if id(c) not in target_set_ids
        and c["texture_score"].dof_mode == "2D_FULL"
        and (n_preview < 2 or c["tracked_ok"])
        and not _inside_target_interior(c)
        and (
            anchor_y_exclude_range_norm is None
            or h_img <= 0
            or not (
                float(anchor_y_exclude_range_norm[0])
                <= (float(c["center"][1]) / float(h_img))
                <= float(anchor_y_exclude_range_norm[1])
            )
        )
        and not any(_boxes_overlap(c["bbox"], t["bbox"], pad=8) for t in selected_targets_raw)
        and min(
            (math.hypot(c["center"][0] - t["center"][0], c["center"][1] - t["center"][1]) for t in selected_targets_raw),
            default=float(eff_spacing),
        )
        >= eff_spacing
    ]
    if n_preview >= 2:
        quiet_anchors = [
            c
            for c in anchor_pool
            if c["rel_rms"] is not None and float(c["rel_rms"]) < anchor_motion_ceiling
        ]
        # Reject outliers whose ego-compensated temporal intensity diff spikes above calm rigid background
        td_vals = [float(c["temp_diff"]) for c in quiet_anchors if c.get("temp_diff") is not None]
        if td_vals:
            td_floor = float(np.percentile(td_vals, 25))
            td_ceiling = max(0.35, 2.5 * td_floor)
            quiet_anchors = [
                c
                for c in quiet_anchors
                if c.get("temp_diff") is None or float(c["temp_diff"]) <= td_ceiling
            ]
        anchor_pool = quiet_anchors

    def _anchor_quality(item: dict[str, Any]) -> float:
        rel_val = float(item["rel_rms"] if item["rel_rms"] is not None else 0.0)
        td_val = float(item["temp_diff"] if item.get("temp_diff") is not None else 0.0)
        periph_bonus = 1.0 + max(0.0, 0.25 - item["border_frac"]) * 3.0
        sharp_w = math.log1p(item["lap_var"]) * (1.0 / max(item["crlb"], 1e-4)) ** 0.2
        return periph_bonus * sharp_w / ((1.0 + 60.0 * rel_val) * (1.0 + 3.0 * td_val))

    selected_anchors_raw: list[dict[str, Any]] = []
    if int(max_anchors) > 0 and anchor_pool:
        best_a0 = max(anchor_pool, key=_anchor_quality)
        selected_anchors_raw.append(best_a0)
        while len(selected_anchors_raw) < int(max_anchors):
            best_next_a: dict[str, Any] | None = None
            best_obj_a = -1.0
            for cand in anchor_pool:
                if any(cand is prev for prev in selected_anchors_raw):
                    continue
                if any(_boxes_overlap(cand["bbox"], prev["bbox"], pad=6) for prev in selected_anchors_raw):
                    continue
                cx, cy = cand["center"]
                min_d = min(
                    math.hypot(cx - prev["center"][0], cy - prev["center"][1])
                    for prev in selected_anchors_raw
                )
                if min_d < eff_spacing:
                    continue
                obj_a = min_d * (_anchor_quality(cand) ** 0.4)
                if obj_a > best_obj_a:
                    best_obj_a = obj_a
                    best_next_a = cand
            if best_next_a is None:
                break
            selected_anchors_raw.append(best_next_a)

    def _map_item_to_native(item: dict[str, Any]) -> tuple[tuple[int, int, int, int], tuple[float, float], int, TextureScore, float | None, float]:
        if work_scale >= 1.0:
            return (
                item["bbox"],
                item["center"],
                int(item["size"]),
                item["texture_score"],
                float(item["preview_rms"]) if item["preview_rms"] is not None else None,
                float(item["crlb"]),
            )
        inv_x = float(orig_w) / float(w_img)
        inv_y = float(orig_h) / float(h_img)
        inv_s = 0.5 * (inv_x + inv_y)
        cx_nat = max(0.0, min(float(orig_w - 1), float(item["center"][0]) * inv_x))
        cy_nat = max(0.0, min(float(orig_h - 1), float(item["center"][1]) * inv_y))
        raw_sz = int(round(int(item["size"]) * inv_s))
        nat_sz = min(valid_sizes_native, key=lambda s: abs(s - raw_sz)) if valid_sizes_native else max(15, raw_sz | 1)
        x0_nat = max(0, min(orig_w - nat_sz, int(round(cx_nat - 0.5 * nat_sz))))
        y0_nat = max(0, min(orig_h - nat_sz, int(round(cy_nat - 0.5 * nat_sz))))
        nat_center = (x0_nat + 0.5 * nat_sz, y0_nat + 0.5 * nat_sz)
        nat_sc = score_patch_texture(native_f0_f32[y0_nat : y0_nat + nat_sz, x0_nat : x0_nat + nat_sz])
        sssig_eff = (
            float(nat_sc.lambda_1)
            if nat_sc.dof_mode == "1D_DIRECTIONAL"
            else max(float(nat_sc.lambda_2), 0.5 * float(nat_sc.sssig))
        )
        nat_crlb = float(sigma_intensity / math.sqrt(max(sssig_eff, 1e-9)))
        nat_rms = float(item["preview_rms"]) * inv_s if item["preview_rms"] is not None else None
        return (x0_nat, y0_nat, nat_sz, nat_sz), nat_center, int(nat_sz), nat_sc, nat_rms, nat_crlb

    if len(selected_targets_raw) > 1:
        xs = [float(item["center"][0]) for item in selected_targets_raw]
        ys = [float(item["center"][1]) for item in selected_targets_raw]
        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)
        if force_radial_axis is not None or x_span >= 1.5 * y_span:
            selected_targets_raw.sort(key=lambda item: (float(item["center"][0]), float(item["center"][1])))
        else:
            row_band = max(24.0, y_span / 3.0)
            y_min = min(ys)
            selected_targets_raw.sort(
                key=lambda item: (round((float(item["center"][1]) - y_min) / row_band), float(item["center"][0]))
            )
    if len(selected_anchors_raw) > 1:
        selected_anchors_raw.sort(key=lambda item: (float(item["center"][0]), float(item["center"][1])))

    targets_out: list[ProposedSensorCandidate] = []
    for idx, item in enumerate(selected_targets_raw):
        nat_bbox, nat_center, nat_size, sc, nat_rms, nat_crlb = _map_item_to_native(item)
        sid = f"auto_T{idx + 1}"
        eff_dof = "1D_DIRECTIONAL" if force_radial_axis is not None else sc.dof_mode
        eff_axis = (
            item.get("radial_axis_unit")
            if force_radial_axis is not None
            else (sc.e1 if sc.dof_mode == "1D_DIRECTIONAL" else None)
        )
        spec = VirtualSensorSpec(
            sensor_id=sid,
            label=f"Auto Target {idx + 1} ({nat_size}px)",
            role="TARGET",
            asset_id=asset_id,
            bbox_xywh=nat_bbox,
            ref_center_px=nat_center,
            tracker_algo="AUTO",
            dof_mode=eff_dof,
            valid_axis_unit=eff_axis,
            plane_relation="UNKNOWN_DEPTH",
        )
        rms_str = f"{nat_rms:.3f} px RMS" if nat_rms is not None else "single-frame geometry"
        targets_out.append(
            ProposedSensorCandidate(
                spec=spec,
                texture_score=sc,
                chosen_subset_size=nat_size,
                blur_laplacian_var=float(item["lap_var"]),
                estimated_crlb_px=nat_crlb,
                preview_rms_px=nat_rms,
                requires_user_confirmation=False,
                selection_rationale=(
                    f"{sc.classification} {nat_size}x{nat_size} px subset selected for CRLB={nat_crlb:.4f} px "
                    f"({rms_str}); placed via farthest-point coverage."
                ),
            )
        )

    anchors_out: list[ProposedSensorCandidate] = []
    target_nat_bboxes = [t.spec.bbox_xywh for t in targets_out]
    anchor_nat_bboxes: list[tuple[int, int, int, int]] = []
    anchor_upgrade_sizes = sorted(valid_sizes_native, reverse=True)
    for idx, item in enumerate(selected_anchors_raw):
        nat_bbox, nat_center, nat_size, sc, nat_rms, nat_crlb = _map_item_to_native(item)
        # Prefer larger 2D_FULL patches (e.g. 45x45 over 21x21) for static reference anchors
        # so H.264 quantization and shot noise average down by ~2x+ without hurting target spatial resolution.
        for cand_sz in anchor_upgrade_sizes:
            if cand_sz <= nat_size:
                break
            x0_try = int(round(nat_center[0] - 0.5 * cand_sz))
            y0_try = int(round(nat_center[1] - 0.5 * cand_sz))
            if x0_try < 0 or y0_try < 0 or (x0_try + cand_sz) > orig_w or (y0_try + cand_sz) > orig_h:
                continue
            cand_bbox = (x0_try, y0_try, cand_sz, cand_sz)
            if any(_boxes_overlap(cand_bbox, tb, pad=6) for tb in target_nat_bboxes):
                continue
            if any(_boxes_overlap(cand_bbox, ab, pad=6) for ab in anchor_nat_bboxes):
                continue
            cand_sc = score_patch_texture(native_f0_f32[y0_try : y0_try + cand_sz, x0_try : x0_try + cand_sz])
            if cand_sc.dof_mode != "2D_FULL":
                continue
            cand_sssig = max(float(cand_sc.lambda_2), 0.5 * float(cand_sc.sssig))
            cand_crlb = float(sigma_intensity / math.sqrt(max(cand_sssig, 1e-9)))
            if cand_crlb <= max(nat_crlb * 1.15, float(crlb_target_px)):
                nat_bbox = cand_bbox
                nat_center = (x0_try + 0.5 * cand_sz, y0_try + 0.5 * cand_sz)
                nat_size = int(cand_sz)
                sc = cand_sc
                nat_crlb = cand_crlb
                break
        anchor_nat_bboxes.append(nat_bbox)
        sid = f"auto_A{idx + 1}"
        spec = VirtualSensorSpec(
            sensor_id=sid,
            label=f"Auto Anchor {idx + 1} (Confirm Depth)",
            role="STATIC_ANCHOR",
            asset_id=asset_id,
            bbox_xywh=nat_bbox,
            ref_center_px=nat_center,
            tracker_algo="ICGN_2D",
            dof_mode="2D_FULL",
            valid_axis_unit=None,
            plane_relation="UNKNOWN_DEPTH",
        )
        rms_str = f"{nat_rms:.4f} px RMS" if nat_rms is not None else "static periphery"
        anchors_out.append(
            ProposedSensorCandidate(
                spec=spec,
                texture_score=sc,
                chosen_subset_size=nat_size,
                blur_laplacian_var=float(item["lap_var"]),
                estimated_crlb_px=nat_crlb,
                preview_rms_px=nat_rms,
                requires_user_confirmation=True,
                selection_rationale=(
                    f"Low-motion peripheral 2D_FULL anchor ({rms_str}, {nat_size}x{nat_size} px); "
                    f"tagged UNKNOWN_DEPTH until operator confirms rigid co-planarity."
                ),
            )
        )

    del native_f0_f32
    notes = [
        f"Evaluated {evaluated_grid_count} grid regions across subset sizes {list(valid_sizes_native)}; "
        f"rejected {rejected_count} low-texture or saturated regions.",
        f"Proposed {len(targets_out)} targets (motion-separated across {n_preview} preview frames) "
        f"and {len(anchors_out)} peripheral anchors.",
    ]
    if anchors_out:
        notes.append(
            "All proposed anchors default to plane_relation='UNKNOWN_DEPTH' and require explicit operator confirmation."
        )
    else:
        notes.append(
            "No genuinely stationary rigid background anchor outside target motion survived texture gates; running anchor-free (fixed camera) unless operator places an anchor manually."
        )

    return AutoMeshProposal(
        frame_width=orig_w,
        frame_height=orig_h,
        targets=targets_out,
        anchors=anchors_out,
        rejected_count=rejected_count,
        evaluated_grid_count=evaluated_grid_count,
        preview_frames_used=n_preview,
        summary_notes=notes,
    )
