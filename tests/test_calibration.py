"""Tests for PhaseSight V2 camera intrinsics, planar homography, and local Jacobians."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from phasesight.calibration import (
    CalibrationGeometryError,
    calibrate_camera_intrinsics,
    compute_local_jacobian,
    estimate_homography_scale_uncertainty,
    fit_planar_homography,
    project_px_to_mm,
    transform_displacement_px_to_mm,
    undistort_points_px,
)
from phasesight.synthetic import generate_multipoint_ods_video, generate_tilted_plane_motion
from phasesight.video import analyse_video_mesh
from phasesight.virtual_sensors import CameraCalibration


def _render_synthetic_checkerboard_views(
    *,
    board_size: tuple[int, int] = (7, 5),
    square_mm: float = 25.0,
    width: int = 640,
    height: int = 480,
    k_true: np.ndarray,
    d_true: np.ndarray,
    n_views: int = 10,
) -> list[np.ndarray]:
    """Render sharp multi-view distorted checkerboard images for intrinsic calibration."""
    cols, rows = board_size
    n_sq_x, n_sq_y = cols + 1, rows + 1
    # High-res flat board texture (1 px per 0.25 mm)
    px_per_mm = 4.0
    bw = int(round((n_sq_x + 2) * square_mm * px_per_mm))
    bh = int(round((n_sq_y + 2) * square_mm * px_per_mm))
    board_img = np.full((bh, bw), 235.0, dtype=np.float32)
    margin_px = int(round(square_mm * px_per_mm))
    sq_px = int(round(square_mm * px_per_mm))
    for r in range(n_sq_y):
        for c in range(n_sq_x):
            if (r + c) % 2 == 0:
                y0 = margin_px + r * sq_px
                x0 = margin_px + c * sq_px
                board_img[y0 : y0 + sq_px, x0 : x0 + sq_px] = 20.0

    # Board local plane coordinates: inner corners sit at (1..cols, 1..rows) * square_mm
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    pts_pix = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
    undist_rays = cv2.undistortPoints(pts_pix, k_true, d_true).reshape(height, width, 2)

    rng = np.random.default_rng(17)
    views: list[np.ndarray] = []
    board_center_mm = np.array([0.5 * (cols - 1) * square_mm, 0.5 * (rows - 1) * square_mm, 0.0])

    for i in range(n_views):
        rx = math.radians(float(rng.uniform(-22.0, 22.0)))
        ry = math.radians(float(rng.uniform(-22.0, 22.0)))
        rz = math.radians(float(rng.uniform(-15.0, 15.0)))
        r_mat, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
        z_dist = float(rng.uniform(340.0, 440.0))
        t_shift = np.array([float(rng.uniform(-25.0, 25.0)), float(rng.uniform(-20.0, 20.0)), z_dist])
        t_vec = t_shift - r_mat @ board_center_mm

        # Intersect normalized camera rays (xn, yn, 1) with plane n^T (X - t) = 0
        normal = r_mat[:, 2]
        rhs = float(np.dot(normal, t_vec))
        denom = (
            normal[0] * undist_rays[:, :, 0]
            + normal[1] * undist_rays[:, :, 1]
            + normal[2]
        )
        lam = rhs / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
        p_cam_x = lam * undist_rays[:, :, 0] - t_vec[0]
        p_cam_y = lam * undist_rays[:, :, 1] - t_vec[1]
        p_cam_z = lam - t_vec[2]

        u_mm = r_mat[0, 0] * p_cam_x + r_mat[1, 0] * p_cam_y + r_mat[2, 0] * p_cam_z
        v_mm = r_mat[0, 1] * p_cam_x + r_mat[1, 1] * p_cam_y + r_mat[2, 1] * p_cam_z

        map_x = ((u_mm + 2.0 * square_mm) * px_per_mm).astype(np.float32)
        map_y = ((v_mm + 2.0 * square_mm) * px_per_mm).astype(np.float32)
        rendered = cv2.remap(
            board_img,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=200.0,
        )
        views.append(np.clip(rendered, 0, 255).astype(np.uint8))

    return views


def test_analytical_jacobian_matches_finite_differences():
    """Analytical J_geom(u0) matches central finite differences of project_px_to_mm to < 1e-7."""
    scene = generate_tilted_plane_motion(tilt_deg=25.0)
    cal = fit_planar_homography(
        scene.cal_image_points_px,
        scene.cal_world_points_mm,
        calibration_id="cal_fd_check",
    )

    eps = 1e-4
    for u0 in scene.quadrant_centers_px:
        j_analytic = compute_local_jacobian((float(u0[0]), float(u0[1])), cal)
        dx_p = project_px_to_mm((u0[0] + eps, u0[1]), cal) - project_px_to_mm((u0[0] - eps, u0[1]), cal)
        dy_p = project_px_to_mm((u0[0], u0[1] + eps), cal) - project_px_to_mm((u0[0], u0[1] - eps), cal)
        j_fd = np.column_stack([dx_p / (2.0 * eps), dy_p / (2.0 * eps)])
        assert np.max(np.abs(j_analytic - j_fd)) < 1e-7


def test_tilted_plane_25deg_quadrant_accuracy_vs_scalar():
    """On a 25-deg tilted plane, local Jacobian recovers mm within <= 1.0% while scalar errs > 9%."""
    scene = generate_tilted_plane_motion(tilt_deg=25.0, amplitude_mm=0.25)
    cal_planar = fit_planar_homography(
        scene.cal_image_points_px,
        scene.cal_world_points_mm,
        calibration_id="cal_25deg",
    )
    cal_scalar = CameraCalibration(
        calibration_id="cal_scalar_center",
        level="SCALAR_LEGACY",
        scalar_mm_per_px=scene.center_scalar_mm_per_px,
    )

    scalar_rel_errors: list[float] = []
    for q in range(4):
        u0 = (float(scene.quadrant_centers_px[q, 0]), float(scene.quadrant_centers_px[q, 1]))
        pred_mm, _ = transform_displacement_px_to_mm(scene.quadrant_disp_px[q], u0, cal_planar)
        true_mm = scene.quadrant_disp_mm[q]
        true_rms = float(np.sqrt(np.mean(np.sum(true_mm ** 2, axis=1))))
        err_rms = float(np.sqrt(np.mean(np.sum((pred_mm - true_mm) ** 2, axis=1))))
        rel_err = err_rms / true_rms
        assert rel_err <= 0.01  # <= 1.0% across all 4 quadrants

        scalar_mm, _ = transform_displacement_px_to_mm(scene.quadrant_disp_px[q], u0, cal_scalar)
        scalar_err_rms = float(np.sqrt(np.mean(np.sum((scalar_mm - true_mm) ** 2, axis=1))))
        scalar_rel_errors.append(scalar_err_rms / true_rms)

    assert max(scalar_rel_errors) > 0.09  # scalar mm/px deviates > 9% at tilted edges


def test_planar_homography_rejects_collinear_and_high_reprojection():
    """Collinear quads, degenerate world quads, and > 1.5 px RMSE raise CalibrationGeometryError."""
    # All 4 collinear
    collinear_img = np.array([[100.0, 100.0], [200.0, 100.0], [300.0, 100.0], [400.0, 100.0]])
    good_wld = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    with pytest.raises(CalibrationGeometryError):
        fit_planar_homography(collinear_img, good_wld, calibration_id="bad_collinear")

    # 3 of 4 collinear
    three_collinear = np.array([[100.0, 100.0], [200.0, 100.0], [300.0, 100.0], [200.0, 300.0]])
    with pytest.raises(CalibrationGeometryError):
        fit_planar_homography(three_collinear, good_wld, calibration_id="bad_3col")

    # Overdetermined noisy points with > 1.5 px reprojection RMSE
    img_5 = np.array(
        [[100.0, 100.0], [400.0, 100.0], [400.0, 350.0], [100.0, 350.0], [250.0, 225.0]]
    )
    wld_5 = np.array(
        [[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0], [50.0, 40.0]]
    )
    img_5_bad = img_5.copy()
    img_5_bad[4] += np.array([12.0, -9.0])
    with pytest.raises(CalibrationGeometryError):
        fit_planar_homography(img_5_bad, wld_5, calibration_id="bad_rmse", max_reprojection_rmse_px=1.5)

    # Pixel-only calibration rejects physical Jacobian / scale uncertainty queries
    cal_px = CameraCalibration(calibration_id="px_only", level="PIXEL_ONLY")
    assert cal_px.physical_scale_rel_unc is None
    with pytest.raises(CalibrationGeometryError):
        compute_local_jacobian((100.0, 100.0), cal_px)
    with pytest.raises(CalibrationGeometryError):
        estimate_homography_scale_uncertainty((100.0, 100.0), cal_px)

    # Unspecified physical_scale_rel_unc propagates only measured reprojection_rmse_px (no silent 1%)
    cal_exact_4pt = fit_planar_homography(
        np.array([[50.0, 50.0], [590.0, 50.0], [590.0, 310.0], [50.0, 310.0]]),
        np.array([[0.0, 0.0], [135.0, 0.0], [135.0, 65.0], [0.0, 65.0]]),
        calibration_id="cal_no_default_1pct",
    )
    assert cal_exact_4pt.physical_scale_rel_unc is None
    assert estimate_homography_scale_uncertainty((320.0, 180.0), cal_exact_4pt) == pytest.approx(0.0)


def test_checkerboard_intrinsics_and_undistort_points():
    """Synthetic distorted checkerboard calibration recovers K, D and reduces point distortion."""
    k_true = np.array([[580.0, 0.0, 320.0], [0.0, 580.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_true = np.array([-0.26, 0.08, 0.0, 0.0, 0.0], dtype=np.float64)
    views = _render_synthetic_checkerboard_views(
        board_size=(7, 5),
        square_mm=25.0,
        width=640,
        height=480,
        k_true=k_true,
        d_true=d_true,
        n_views=10,
    )
    intrinsics = calibrate_camera_intrinsics(
        views,
        board_size=(7, 5),
        square_size_mm=25.0,
        camera_id="synth_cam",
        calibration_id="cal_intr_01",
        max_reprojection_rmse_px=1.5,
    )
    assert intrinsics.level == "PIXEL_ONLY"
    assert intrinsics.camera_matrix_k is not None
    assert intrinsics.dist_coeffs is not None
    assert intrinsics.reprojection_rmse_px is not None
    assert intrinsics.reprojection_rmse_px <= 1.5

    # Project known undistorted peripheral points through distortion, then undistort via calibrated K, D
    pts_ideal = np.array([[80.0, 70.0], [560.0, 80.0], [550.0, 410.0], [90.0, 400.0]], dtype=np.float64)
    pts_norm = np.column_stack(
        [(pts_ideal[:, 0] - k_true[0, 2]) / k_true[0, 0], (pts_ideal[:, 1] - k_true[1, 2]) / k_true[1, 1], np.ones(4)]
    )
    pts_dist, _ = cv2.projectPoints(
        pts_norm, np.zeros(3), np.zeros(3), k_true, d_true
    )
    pts_dist = pts_dist.reshape(-1, 2)
    raw_err = float(np.sqrt(np.mean(np.sum((pts_dist - pts_ideal) ** 2, axis=1))))

    pts_recovered = undistort_points_px(pts_dist, intrinsics)
    undist_err = float(np.sqrt(np.mean(np.sum((pts_recovered - pts_ideal) ** 2, axis=1))))
    assert raw_err > 10.0
    assert undist_err < 0.1 * raw_err


def test_analyse_video_mesh_with_planar_calibration(tmp_path: Path):
    """analyse_video_mesh attaches physical_pos_mm, local_jacobian_mm_per_px, and disp_mm."""
    mp4_path = tmp_path / "calibrated_mesh.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.5, -0.5, -1.0),
        fps=60.0,
        duration_s=1.5,
        frequency_hz=8.5,
        base_amplitude_px=0.5,
        include_static_anchor=True,
        output_path=mp4_path,
    )
    img_quad = np.array([[50.0, 40.0], [590.0, 40.0], [590.0, 320.0], [50.0, 320.0]])
    wld_quad = img_quad * 0.25
    cal = fit_planar_homography(img_quad, wld_quad, calibration_id="cal_mesh_video")

    report = analyse_video_mesh(
        mp4_path,
        scene.sensors,
        output_dir=tmp_path / "out",
        fps_override=60.0,
        calibration=cal,
    )
    assert report["calibration"] is not None
    assert report["disp_mm"] is not None
    assert report["disp_mm"].shape == (4, len(scene.frames), 2)
    assert report["ego_motion"]["tier_used"] == "TIER1_TRANSLATION"
    assert report["sensors"][0]["spec"]["physical_pos_mm"] is not None
    assert report["sensors"][0]["spec"]["local_jacobian_mm_per_px"] is not None
    assert report["sensors"][0]["x_axis"]["rms_displacement_mm"] is not None
