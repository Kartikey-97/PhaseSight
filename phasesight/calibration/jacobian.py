"""Exact local displacement Jacobians and homography scale uncertainty for PhaseSight V2."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from phasesight.calibration.intrinsics import CalibrationGeometryError, undistort_points_px
from phasesight.virtual_sensors.models import CameraCalibration


def compute_local_jacobian(
    u0_px: tuple[float, float] | Sequence[float],
    calibration: CameraCalibration,
) -> np.ndarray:
    """Compute the exact 2x2 local displacement Jacobian J_geom(u0) in mm/px."""
    if calibration.level == "PIXEL_ONLY":
        raise CalibrationGeometryError(
            "Cannot compute local physical Jacobian for PIXEL_ONLY calibration"
        )
    if calibration.level == "SCALAR_LEGACY":
        if calibration.scalar_mm_per_px is None:
            raise CalibrationGeometryError("SCALAR_LEGACY calibration is missing scalar_mm_per_px")
        return float(calibration.scalar_mm_per_px) * np.eye(2, dtype=np.float64)

    if calibration.homography_px_to_mm is None:
        raise CalibrationGeometryError(
            "PLANAR_CALIBRATED calibration is missing homography_px_to_mm"
        )

    u0_undist = undistort_points_px(np.asarray(u0_px, dtype=np.float64), calibration)
    u = float(u0_undist[0])
    v = float(u0_undist[1])

    h = np.asarray(calibration.homography_px_to_mm, dtype=np.float64)
    nx = h[0, 0] * u + h[0, 1] * v + h[0, 2]
    ny = h[1, 0] * u + h[1, 1] * v + h[1, 2]
    w = h[2, 0] * u + h[2, 1] * v + h[2, 2]
    if abs(w) <= 1e-12:
        raise CalibrationGeometryError(
            f"Homography denominator W is near zero at u0={u0_px}"
        )

    inv_w2 = 1.0 / (w * w)
    return inv_w2 * np.array(
        [
            [h[0, 0] * w - h[2, 0] * nx, h[0, 1] * w - h[2, 1] * nx],
            [h[1, 0] * w - h[2, 0] * ny, h[1, 1] * w - h[2, 1] * ny],
        ],
        dtype=np.float64,
    )


def try_compute_local_jacobian(
    u0_px: tuple[float, float] | Sequence[float],
    calibration: CameraCalibration | None,
) -> np.ndarray | None:
    """Return 2x2 J_geom(u0) if calibration supports physical units, else None."""
    if calibration is None or calibration.level == "PIXEL_ONLY":
        return None
    return compute_local_jacobian(u0_px, calibration)


def transform_displacement_px_to_mm(
    disp_px: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    u0_px: tuple[float, float] | Sequence[float],
    calibration: CameraCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Map small local pixel displacements delta_u(t) to millimetres via delta_X = J_geom @ delta_u."""
    j_geom = compute_local_jacobian(u0_px, calibration)
    arr = np.asarray(disp_px, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 2:
            raise ValueError(f"1D displacement must have length 2, got {arr.shape}")
        disp_mm = j_geom @ arr
        return disp_mm, j_geom
    if arr.ndim == 2 and arr.shape[1] == 2:
        disp_mm = (j_geom @ arr.T).T
        return disp_mm, j_geom
    raise ValueError(f"disp_px must have shape (2,) or (T, 2), got {arr.shape}")


def estimate_homography_scale_uncertainty(
    u0_px: tuple[float, float] | Sequence[float],
    calibration: CameraCalibration,
    image_points_px: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> float:
    """Propagate reprojection RMSE and physical scale tolerance into local relative uncertainty."""
    if calibration.level == "PIXEL_ONLY":
        raise CalibrationGeometryError(
            "Cannot estimate physical scale uncertainty for PIXEL_ONLY calibration"
        )
    u_phys = (
        float(calibration.physical_scale_rel_unc)
        if calibration.physical_scale_rel_unc is not None
        else 0.0
    )
    if calibration.level == "SCALAR_LEGACY":
        return u_phys

    sigma_reproj = float(calibration.reprojection_rmse_px or 0.0)
    if sigma_reproj <= 0.0:
        return u_phys

    u0_undist = undistort_points_px(np.asarray(u0_px, dtype=np.float64), calibration)
    if image_points_px is not None:
        pts = undistort_points_px(np.asarray(image_points_px, dtype=np.float64), calibration)
        centroid = np.mean(pts, axis=0)
        radii = np.linalg.norm(pts - centroid, axis=1)
        span_px = max(10.0, float(np.median(radii)) * 2.0)
        dist_from_center = float(np.linalg.norm(u0_undist - centroid))
        leverage = 1.0 + (dist_from_center / span_px)
    else:
        span_px = 200.0
        leverage = 1.0

    u_geom_rel = (math.sqrt(2.0) * sigma_reproj / span_px) * leverage
    return float(math.hypot(u_phys, u_geom_rel))


def resolve_1d_projection_unit_vector(
    valid_axis_unit: tuple[float, float] | Sequence[float],
    ref_center_px: tuple[float, float] | Sequence[float],
    calibration: CameraCalibration | None,
    *,
    use_mm: bool,
    axis_col: int,
) -> np.ndarray:
    """Push a 1D pixel unit axis into calibrated mm (when active) and align sign with axis_col."""
    u_vec = np.array(
        [float(valid_axis_unit[0]), float(valid_axis_unit[1])],
        dtype=np.float64,
    )
    if use_mm and calibration is not None:
        j_local = try_compute_local_jacobian(ref_center_px, calibration)
        if j_local is not None:
            u_mm = j_local @ u_vec
            u_mm_norm = float(np.linalg.norm(u_mm))
            if u_mm_norm > 1e-12:
                u_vec = u_mm / u_mm_norm
    u_norm = float(np.linalg.norm(u_vec))
    if u_norm > 1e-12:
        u_vec = u_vec / u_norm
    if abs(float(u_vec[axis_col])) > 1e-6 and float(u_vec[axis_col]) < 0.0:
        u_vec = -u_vec
    return u_vec

