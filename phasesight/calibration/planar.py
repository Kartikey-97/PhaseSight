"""Planar target-plane homography calibration and geometric validation for PhaseSight V2."""

from __future__ import annotations

from itertools import combinations
import math
from typing import Sequence

import cv2
import numpy as np

from phasesight.calibration.intrinsics import CalibrationGeometryError, undistort_points_px
from phasesight.virtual_sensors.models import CameraCalibration


def _validate_non_collinear_quad(points: np.ndarray, name: str, min_height: float) -> None:
    """Reject coincident, rank-deficient, or collinear point sets before fitting homography."""
    n = len(points)
    if n < 4:
        raise CalibrationGeometryError(f"{name} requires at least 4 points, got {n}")

    # 1. Global covariance rank check
    centered = points - np.mean(points, axis=0)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    s1 = float(svals[0])
    s2 = float(svals[1]) if len(svals) > 1 else 0.0
    if s1 <= 1e-6 or (s2 / s1) < 1e-3 or s2 < min_height * 0.5:
        raise CalibrationGeometryError(
            f"{name} points are collinear or span near-zero area (s2/s1={s2 / max(s1, 1e-12):.2e})"
        )

    # 2. Pairwise minimum separation check
    diffs = points[:, None, :] - points[None, :, :]
    dist_mat = np.sqrt(np.sum(diffs * diffs, axis=-1))
    np.fill_diagonal(dist_mat, math.inf)
    if float(np.min(dist_mat)) < 1e-3:
        raise CalibrationGeometryError(f"{name} contains duplicate or near-coincident points")

    # 3. Ensure at least one 4-point subset has all 4 triangles strictly non-degenerate
    def _triangle_height(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ab = float(np.linalg.norm(b - a))
        bc = float(np.linalg.norm(c - b))
        ca = float(np.linalg.norm(a - c))
        max_edge = max(ab, bc, ca)
        if max_edge <= 1e-9:
            return 0.0
        twice_area = abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
        return twice_area / max_edge

    # Check extreme points first so regular grids (e.g. 9x6 checkerboards) validate in O(N),
    # then fall back to first 70 combinations (exact for N <= 8).
    found_valid_quad = False
    centroid = np.mean(points, axis=0)
    rad_dist = np.linalg.norm(points - centroid, axis=1)
    extreme_idx: list[int] = []
    for cand_idx in (
        int(np.argmin(points[:, 0] + points[:, 1])),
        int(np.argmax(points[:, 0] + points[:, 1])),
        int(np.argmin(points[:, 0] - points[:, 1])),
        int(np.argmax(points[:, 0] - points[:, 1])),
        int(np.argmin(points[:, 0])),
        int(np.argmax(points[:, 0])),
        int(np.argmin(points[:, 1])),
        int(np.argmax(points[:, 1])),
        int(np.argmax(rad_dist)),
    ):
        if cand_idx not in extreme_idx:
            extreme_idx.append(cand_idx)
    for quad_idx in combinations(extreme_idx, 4):
        q = points[list(quad_idx)]
        min_tri_h = min(_triangle_height(q[i], q[j], q[k]) for i, j, k in combinations(range(4), 3))
        if min_tri_h >= min_height:
            found_valid_quad = True
            break

    if not found_valid_quad:
        for idx_checked, quad_idx in enumerate(combinations(range(n), 4)):
            if idx_checked >= 70 and n > 8:
                break
            q = points[list(quad_idx)]
            min_tri_h = min(_triangle_height(q[i], q[j], q[k]) for i, j, k in combinations(range(4), 3))
            if min_tri_h >= min_height:
                found_valid_quad = True
                break

    if not found_valid_quad:
        raise CalibrationGeometryError(
            f"{name} does not contain 4 non-collinear points in general position "
            f"(triangle height < {min_height})"
        )


def _apply_homography(h_mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project (N, 2) points through 3x3 homography h_mat."""
    hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)]) @ h_mat.T
    w = hom[:, 2]
    if np.any(np.abs(w) <= 1e-12):
        raise CalibrationGeometryError("Homography projection crosses horizon (W near zero)")
    if np.any(w > 0.0) and np.any(w < 0.0):
        raise CalibrationGeometryError("Homography exhibits projective sign flip across points")
    return hom[:, :2] / w[:, None]


def fit_planar_homography(
    image_points_px: np.ndarray | Sequence[Sequence[float]],
    world_points_mm: np.ndarray | Sequence[Sequence[float]],
    calibration_id: str,
    *,
    intrinsics: CameraCalibration | None = None,
    max_reprojection_rmse_px: float = 1.5,
    physical_scale_rel_unc: float | None = None,
    plane_label: str = "primary_machine_plane",
    ransac_reproj_threshold_px: float = 3.0,
) -> CameraCalibration:
    """Solve planar homography H_px_to_mm from >= 4 co-planar correspondences.

    Undistorts image_points_px using intrinsics when supplied, enforces non-collinearity,
    minimizes pixel-domain reprojection error (fitting H_mm_to_px and inverting), and
    rejects fits whose pixel reprojection RMSE exceeds max_reprojection_rmse_px.
    """
    img_pts = np.asarray(image_points_px, dtype=np.float64)
    wld_pts = np.asarray(world_points_mm, dtype=np.float64)
    if img_pts.ndim != 2 or img_pts.shape[1] != 2:
        raise CalibrationGeometryError(f"image_points_px must have shape (N, 2), got {img_pts.shape}")
    if wld_pts.ndim != 2 or wld_pts.shape[1] != 2:
        raise CalibrationGeometryError(f"world_points_mm must have shape (N, 2), got {wld_pts.shape}")
    if len(img_pts) != len(wld_pts):
        raise CalibrationGeometryError(
            f"Point count mismatch: {len(img_pts)} image points vs {len(wld_pts)} world points"
        )
    if not (np.all(np.isfinite(img_pts)) and np.all(np.isfinite(wld_pts))):
        raise CalibrationGeometryError("Calibration points contain non-finite values")

    undist_img_pts = undistort_points_px(img_pts, intrinsics)
    _validate_non_collinear_quad(undist_img_pts, "image_points_px", min_height=2.0)
    _validate_non_collinear_quad(wld_pts, "world_points_mm", min_height=1e-2)

    method = 0 if len(undist_img_pts) == 4 else cv2.RANSAC
    h_mm_to_px, _ = cv2.findHomography(
        wld_pts,
        undist_img_pts,
        method=method,
        ransacReprojThreshold=float(ransac_reproj_threshold_px),
    )
    if h_mm_to_px is None or h_mm_to_px.shape != (3, 3) or not np.all(np.isfinite(h_mm_to_px)):
        raise CalibrationGeometryError("cv2.findHomography failed to estimate a valid planar homography")

    det = float(np.linalg.det(h_mm_to_px))
    if abs(det) <= 1e-12:
        raise CalibrationGeometryError("Estimated planar homography is singular")

    # Compute true pixel reprojection RMSE across all correspondences
    reproj_px = _apply_homography(h_mm_to_px, wld_pts)
    sq_err = np.sum((reproj_px - undist_img_pts) ** 2, axis=1)
    reprojection_rmse_px = float(np.sqrt(np.mean(sq_err)))

    if reprojection_rmse_px > float(max_reprojection_rmse_px):
        raise CalibrationGeometryError(
            f"Planar homography reprojection RMSE {reprojection_rmse_px:.3f} px exceeds "
            f"max_reprojection_rmse_px={max_reprojection_rmse_px:.3f} px"
        )

    h_px_to_mm = np.linalg.inv(h_mm_to_px)
    if abs(h_px_to_mm[2, 2]) > 1e-12:
        h_px_to_mm = h_px_to_mm / h_px_to_mm[2, 2]
    else:
        h_px_to_mm = h_px_to_mm / np.linalg.norm(h_px_to_mm)

    # Verify inverse projection is well-behaved across all calibration landmarks
    _ = _apply_homography(h_px_to_mm, undist_img_pts)

    return CameraCalibration(
        calibration_id=calibration_id,
        level="PLANAR_CALIBRATED",
        camera_matrix_k=intrinsics.camera_matrix_k if intrinsics is not None else None,
        dist_coeffs=intrinsics.dist_coeffs if intrinsics is not None else None,
        homography_px_to_mm=h_px_to_mm.astype(np.float64).tolist(),
        scalar_mm_per_px=None,
        reprojection_rmse_px=reprojection_rmse_px,
        physical_scale_rel_unc=float(physical_scale_rel_unc) if physical_scale_rel_unc is not None else None,
        plane_label=plane_label,
    )


def project_px_to_mm(
    points_px: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    calibration: CameraCalibration,
) -> np.ndarray:
    """Project pixel coordinate(s) onto the calibrated target plane in millimetres."""
    if calibration.level == "PIXEL_ONLY":
        raise CalibrationGeometryError("Cannot project PIXEL_ONLY calibration to physical millimetres")

    arr = np.asarray(points_px, dtype=np.float64)
    single_point = arr.ndim == 1
    pts_2d = arr.reshape(1, 2) if single_point else arr

    if calibration.level == "SCALAR_LEGACY":
        if calibration.scalar_mm_per_px is None:
            raise CalibrationGeometryError("SCALAR_LEGACY calibration is missing scalar_mm_per_px")
        out = pts_2d * float(calibration.scalar_mm_per_px)
        return out[0] if single_point else out

    if calibration.homography_px_to_mm is None:
        raise CalibrationGeometryError("PLANAR_CALIBRATED calibration is missing homography_px_to_mm")

    undist = undistort_points_px(pts_2d, calibration)
    h_mat = np.asarray(calibration.homography_px_to_mm, dtype=np.float64)
    out = _apply_homography(h_mat, undist)
    return out[0] if single_point else out
