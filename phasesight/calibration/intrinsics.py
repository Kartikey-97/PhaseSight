"""Camera intrinsics calibration and coordinate undistortion for PhaseSight V2."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from phasesight.virtual_sensors.models import CameraCalibration


class CalibrationGeometryError(ValueError):
    """Raised when calibration geometry is collinear, rank-deficient, or fails reprojection gates."""


def _to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a 2D/3D image frame to contiguous uint8 grayscale without mutating caller input."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise CalibrationGeometryError("Calibration frame must be a non-empty NumPy array")
    if frame.ndim == 3:
        if frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.shape[2] == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            raise CalibrationGeometryError(f"Unsupported channel count {frame.shape[2]}")
    elif frame.ndim == 2:
        gray = frame
    else:
        raise CalibrationGeometryError(f"Unsupported frame dimensionality {frame.ndim}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(gray)


def calibrate_camera_intrinsics(
    frames_gray: Sequence[np.ndarray],
    board_size: tuple[int, int],
    square_size_mm: float,
    camera_id: str,
    calibration_id: str,
    *,
    min_valid_views: int = 3,
    max_reprojection_rmse_px: float = 1.5,
    fix_k3: bool = True,
) -> CameraCalibration:
    """Calibrate camera matrix K and distortion D from multi-view checkerboard images."""
    if not frames_gray:
        raise CalibrationGeometryError("At least one calibration frame is required")
    cols, rows = int(board_size[0]), int(board_size[1])
    if cols < 3 or rows < 3:
        raise CalibrationGeometryError(f"board_size must be at least (3, 3), got {board_size}")
    sq_mm = float(square_size_mm)
    if not math.isfinite(sq_mm) or sq_mm <= 0.0:
        raise CalibrationGeometryError(f"square_size_mm must be finite and > 0, got {square_size_mm}")

    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * np.float32(sq_mm)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    for frame in frames_gray:
        gray = _to_gray_uint8(frame)
        h, w = gray.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            raise CalibrationGeometryError(
                f"Inconsistent calibration frame dimensions: expected {img_size}, got {(w, h)}"
            )

        found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags=cb_flags)
        if not found and hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
        if not found or corners is None:
            continue

        refined = cv2.cornerSubPix(gray, corners.astype(np.float32), (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(refined)

    if len(img_points) < max(1, int(min_valid_views)):
        raise CalibrationGeometryError(
            f"Detected checkerboard in only {len(img_points)}/{len(frames_gray)} frames "
            f"(minimum {min_valid_views} required)"
        )

    assert img_size is not None
    cal_flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rmse, camera_k, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None, flags=cal_flags
    )
    if (
        not math.isfinite(float(rmse))
        or not np.all(np.isfinite(camera_k))
        or not np.all(np.isfinite(dist_coeffs))
    ):
        raise CalibrationGeometryError("cv2.calibrateCamera produced non-finite parameters")

    if float(rmse) > float(max_reprojection_rmse_px):
        raise CalibrationGeometryError(
            f"Intrinsic calibration reprojection RMSE {float(rmse):.3f} px exceeds "
            f"max_reprojection_rmse_px={max_reprojection_rmse_px:.3f} px"
        )

    return CameraCalibration(
        calibration_id=calibration_id,
        level="PIXEL_ONLY",
        camera_matrix_k=camera_k.astype(np.float64).tolist(),
        dist_coeffs=dist_coeffs.reshape(-1).astype(np.float64).tolist(),
        homography_px_to_mm=None,
        scalar_mm_per_px=None,
        reprojection_rmse_px=float(rmse),
        plane_label=f"intrinsics:{camera_id.strip() or 'camera'}",
    )


def calibrate_camera_intrinsics_charuco(
    frames_gray: Sequence[np.ndarray],
    squares_x: int,
    squares_y: int,
    square_length_mm: float,
    marker_length_mm: float,
    camera_id: str,
    calibration_id: str,
    *,
    aruco_dict_id: int | None = None,
    min_valid_views: int = 3,
    min_corners_per_view: int = 6,
    max_reprojection_rmse_px: float = 1.5,
    fix_k3: bool = True,
) -> CameraCalibration:
    """Calibrate intrinsics using a ChArUco board when cv2.aruco is available."""
    if not hasattr(cv2, "aruco"):
        raise CalibrationGeometryError("OpenCV aruco module is not available for ChArUco calibration")
    if not frames_gray:
        raise CalibrationGeometryError("At least one calibration frame is required")

    dict_id = (
        int(aruco_dict_id)
        if aruco_dict_id is not None
        else int(cv2.aruco.DICT_4X4_50)
    )
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_length_mm),
        float(marker_length_mm),
        aruco_dict,
    )
    detector = cv2.aruco.CharucoDetector(board)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None
    chessboard_corners_3d = board.getChessboardCorners()

    for frame in frames_gray:
        gray = _to_gray_uint8(frame)
        h, w = gray.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            raise CalibrationGeometryError(
                f"Inconsistent calibration frame dimensions: expected {img_size}, got {(w, h)}"
            )
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
        if (
            charuco_corners is None
            or charuco_ids is None
            or len(charuco_ids) < int(min_corners_per_view)
        ):
            continue
        ids_flat = charuco_ids.reshape(-1)
        obj_points.append(chessboard_corners_3d[ids_flat].astype(np.float32))
        img_points.append(charuco_corners.reshape(-1, 1, 2).astype(np.float32))

    if len(img_points) < max(1, int(min_valid_views)):
        raise CalibrationGeometryError(
            f"Detected ChArUco board in only {len(img_points)}/{len(frames_gray)} frames "
            f"(minimum {min_valid_views} required)"
        )

    assert img_size is not None
    cal_flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rmse, camera_k, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None, flags=cal_flags
    )
    if float(rmse) > float(max_reprojection_rmse_px):
        raise CalibrationGeometryError(
            f"ChArUco calibration RMSE {float(rmse):.3f} px exceeds {max_reprojection_rmse_px:.3f} px"
        )

    return CameraCalibration(
        calibration_id=calibration_id,
        level="PIXEL_ONLY",
        camera_matrix_k=camera_k.astype(np.float64).tolist(),
        dist_coeffs=dist_coeffs.reshape(-1).astype(np.float64).tolist(),
        homography_px_to_mm=None,
        scalar_mm_per_px=None,
        reprojection_rmse_px=float(rmse),
        plane_label=f"charuco:{camera_id.strip() or 'camera'}",
    )


def undistort_points_px(
    points_px: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    calibration: CameraCalibration | None,
) -> np.ndarray:
    """Undistort 2D pixel coordinates using cv2.undistortPoints(..., P=K) without warping frames."""
    arr = np.asarray(points_px, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("points_px contains non-finite values")

    single_point = arr.ndim == 1
    if single_point:
        if arr.shape[0] != 2:
            raise ValueError(f"1D point must have length 2, got {arr.shape}")
        pts_2d = arr.reshape(1, 2)
    elif arr.ndim == 2 and arr.shape[1] == 2:
        pts_2d = arr
    else:
        raise ValueError(f"points_px must have shape (2,) or (N, 2), got {arr.shape}")

    if (
        calibration is None
        or calibration.camera_matrix_k is None
        or calibration.dist_coeffs is None
    ):
        return pts_2d[0].copy() if single_point else pts_2d.copy()

    k_mat = np.asarray(calibration.camera_matrix_k, dtype=np.float64)
    d_vec = np.asarray(calibration.dist_coeffs, dtype=np.float64)
    if np.allclose(d_vec, 0.0):
        return pts_2d[0].copy() if single_point else pts_2d.copy()

    undist = cv2.undistortPoints(
        pts_2d.reshape(-1, 1, 2),
        k_mat,
        d_vec,
        P=k_mat,
    ).reshape(-1, 2)
    return undist[0] if single_point else undist
