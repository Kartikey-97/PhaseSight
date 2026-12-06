from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
from scipy import ndimage as ndi

from .tracker import ROI
from .virtual_sensors.mesh import VirtualSensorTimeSeries
from .virtual_sensors.models import VirtualSensorSpec
from .virtual_sensors.selector import TEXTURE_ICGN_2D, TextureScore


@dataclass(frozen=True)
class SyntheticConfig:
    fps: int = 60
    duration_s: float = 10.0
    vibration_frequency_hz: float = 8.5
    vibration_amplitude_px: float = 0.35
    second_harmonic_amplitude_px: float = 0.0
    camera_frequency_hz: float = 0.7
    camera_amplitude_px: float = 0.65
    camera_y_amplitude_px: float = 0.25
    lighting_flicker_hz: float = 100.0
    lighting_flicker_depth: float = 0.08
    noise_sigma: float = 1.5
    seed: int = 7
    width: int = 640
    height: int = 360


DEFAULT_TARGET_ROI = ROI(360, 110, 160, 160)
DEFAULT_ANCHOR_ROI = ROI(60, 100, 160, 160)


def make_scene(config: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    """Generate frames and ground-truth relative target displacement in px."""
    rng = np.random.default_rng(config.seed)
    base = rng.normal(127.0, 35.0, (config.height, config.width)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    base = np.clip(base, 0, 255).astype(np.uint8)

    target = DEFAULT_TARGET_ROI
    anchor = DEFAULT_ANCHOR_ROI
    target.validate(base.shape, name="target ROI")
    anchor.validate(base.shape, name="anchor ROI")

    base_target = target.crop(base).copy()
    frames: list[np.ndarray] = []
    truth: list[float] = []
    count = int(round(config.fps * config.duration_s))

    for index in range(count):
        t = index / config.fps
        target_dx = config.vibration_amplitude_px * np.sin(
            2.0 * np.pi * config.vibration_frequency_hz * t
        )
        if config.second_harmonic_amplitude_px:
            target_dx += config.second_harmonic_amplitude_px * np.sin(
                2.0 * np.pi * 2.0 * config.vibration_frequency_hz * t + 0.25
            )
        camera_dx = config.camera_amplitude_px * np.sin(
            2.0 * np.pi * config.camera_frequency_hz * t
        )
        camera_dy = config.camera_y_amplitude_px * np.sin(
            2.0 * np.pi * 0.43 * t + 0.3
        )

        target_patch = cv2.warpAffine(
            base_target,
            np.float32([[1.0, 0.0, target_dx], [0.0, 1.0, 0.0]]),
            (target.width, target.height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )
        scene = base.copy()
        scene[target.y : target.y + target.height, target.x : target.x + target.width] = target_patch
        frame = cv2.warpAffine(
            scene,
            np.float32([[1.0, 0.0, camera_dx], [0.0, 1.0, camera_dy]]),
            (config.width, config.height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )

        # Global gain modulation models illumination flicker. A camera-only
        # case sets target vibration amplitude to zero but keeps all nuisances.
        gain = 1.0 + config.lighting_flicker_depth * np.sin(
            2.0 * np.pi * config.lighting_flicker_hz * t
        )
        frame = frame.astype(np.float32) * gain + rng.normal(
            0.0, config.noise_sigma, frame.shape
        )
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        truth.append(float(target_dx))

    return np.stack(frames), np.asarray(truth, dtype=np.float64)


def write_video(path: str | Path, frames: np.ndarray, fps: int) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape (N, H, W, 3)")
    height, width = frames.shape[1:3]
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4 video; check OpenCV video codec support")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


@dataclass(frozen=True)
class MultipointSyntheticScene:
    """Synthetic multi-sensor ODS/occlusion clip with exact per-sensor ground truth."""

    frames: np.ndarray  # (T, H, W, 3) uint8
    timestamps_s: np.ndarray  # (T,) float64
    sensors: list[VirtualSensorSpec]
    ground_truth_px: np.ndarray  # (M, T, 2) float64 total pixel motion at sensor
    structural_truth_px: np.ndarray  # (M, T, 2) float64 structural vibration only
    camera_shake_px: np.ndarray  # (T, 2) float64
    video_path: Path | None = None


@dataclass(frozen=True)
class DirectionalEdgeScene:
    """Synthetic oblique 1D sinusoidal edge scene for aperture-regime validation."""

    frames: np.ndarray  # (T, H, W, 3) uint8
    timestamps_s: np.ndarray  # (T,) float64
    sensor: VirtualSensorSpec
    normal_unit: tuple[float, float]
    true_shift_2d_px: np.ndarray  # (T, 2) float64
    expected_normal_disp_px: np.ndarray  # (T,) float64


def _make_textured_patch(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """Generate a high-contrast smooth speckle pattern suitable for sub-pixel DIC."""
    tex = rng.normal(127.0, 48.0, (height, width)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.0)
    return np.clip(tex, 12.0, 243.0).astype(np.float32)


def generate_multipoint_ods_video(
    *,
    mode_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    fps: float = 60.0,
    duration_s: float = 2.0,
    frequency_hz: float = 8.5,
    base_amplitude_px: float = 0.5,
    vibration_axis: tuple[float, float] = (1.0, 0.0),
    camera_shake_amp_px: tuple[float, float] = (0.0, 0.0),
    camera_shake_freq_hz: float = 1.3,
    noise_sigma: float = 0.2,
    width: int = 640,
    height: int = 360,
    subset_size: int = 41,
    block_size: int = 72,
    include_static_anchor: bool = False,
    occlusion_sensor_idx: int | None = None,
    occlusion_frame_range: tuple[int, int] | None = None,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> MultipointSyntheticScene:
    """Generate a multi-point oscillating synthetic video with optional anchor & occlusion bar."""
    weights = [float(w) for w in mode_weights]
    n_targets = len(weights)
    if n_targets < 1:
        raise ValueError("mode_weights must contain at least one sensor weight")

    ax_x, ax_y = float(vibration_axis[0]), float(vibration_axis[1])
    ax_norm = math.hypot(ax_x, ax_y)
    if ax_norm <= 1e-9:
        raise ValueError("vibration_axis must be non-zero")
    ux, uy = ax_x / ax_norm, ax_y / ax_norm

    rng = np.random.default_rng(seed)
    bg = np.full((height, width), 127.0, dtype=np.float32)

    n_cols = n_targets
    margin_x = max(24, (width - n_cols * block_size) // (n_cols + 1))
    step_x = block_size + margin_x
    start_x = max(16, (width - (n_cols * block_size + (n_cols - 1) * margin_x)) // 2)
    target_y = max(20, (height - block_size) // 2 - (35 if include_static_anchor else 0))

    sensors: list[VirtualSensorSpec] = []
    block_bounds: list[tuple[int, int, int, int]] = []
    block_textures: list[np.ndarray] = []

    offset_in_block = (block_size - subset_size) // 2
    for idx in range(n_targets):
        bx = start_x + idx * step_x
        by = target_y
        if bx + block_size > width or by + block_size > height:
            raise ValueError(
                f"Target block {idx} ({bx},{by},{block_size}) exceeds frame {width}x{height}"
            )
        sx = bx + offset_in_block
        sy = by + offset_in_block
        sensors.append(
            VirtualSensorSpec(
                sensor_id=f"s_target_{idx}",
                label=f"Target {idx + 1}",
                role="TARGET",
                asset_id="synthetic_ods_asset",
                bbox_xywh=(sx, sy, subset_size, subset_size),
                ref_center_px=(sx + subset_size / 2.0, sy + subset_size / 2.0),
            )
        )
        block_bounds.append((bx, by, block_size, block_size))
        block_textures.append(_make_textured_patch(rng, block_size, block_size))

    if include_static_anchor:
        ax = max(16, (width - block_size) // 2)
        ay = min(height - block_size - 12, target_y + block_size + 28)
        sx = ax + offset_in_block
        sy = ay + offset_in_block
        sensors.append(
            VirtualSensorSpec(
                sensor_id="s_anchor_0",
                label="Static Anchor 0",
                role="STATIC_ANCHOR",
                asset_id="synthetic_ods_asset",
                bbox_xywh=(sx, sy, subset_size, subset_size),
                ref_center_px=(sx + subset_size / 2.0, sy + subset_size / 2.0),
                plane_relation="COPLANAR_VERIFIED",
            )
        )
        block_bounds.append((ax, ay, block_size, block_size))
        block_textures.append(_make_textured_patch(rng, block_size, block_size))

    total_sensors = len(sensors)
    n_frames = max(2, int(round(fps * duration_s)))
    timestamps = np.arange(n_frames, dtype=np.float64) / float(fps)
    structural_truth = np.zeros((total_sensors, n_frames, 2), dtype=np.float64)
    total_truth = np.zeros((total_sensors, n_frames, 2), dtype=np.float64)
    cam_shake = np.zeros((n_frames, 2), dtype=np.float64)
    frames_list: list[np.ndarray] = []

    occ_start, occ_end = occlusion_frame_range if occlusion_frame_range is not None else (-1, -1)

    for k in range(n_frames):
        t = float(timestamps[k])
        cx = camera_shake_amp_px[0] * math.sin(2.0 * math.pi * camera_shake_freq_hz * t)
        cy = camera_shake_amp_px[1] * math.sin(2.0 * math.pi * camera_shake_freq_hz * t + 0.4)
        cam_shake[k, 0] = cx
        cam_shake[k, 1] = cy

        canvas = bg.copy()
        for m, (bx, by, bw, bh) in enumerate(block_bounds):
            if m < n_targets:
                amp = weights[m] * base_amplitude_px * math.sin(2.0 * math.pi * frequency_hz * t)
                sdx, sdy = amp * ux, amp * uy
            else:
                sdx, sdy = 0.0, 0.0

            structural_truth[m, k, 0] = sdx
            structural_truth[m, k, 1] = sdy
            total_truth[m, k, 0] = sdx + cx
            total_truth[m, k, 1] = sdy + cy

            warped_block = ndi.shift(
                block_textures[m],
                (sdy, sdx),
                order=3,
                mode="reflect",
                prefilter=True,
            )
            canvas[by : by + bh, bx : bx + bw] = warped_block

        if abs(cx) > 0.0 or abs(cy) > 0.0:
            canvas = ndi.shift(
                canvas,
                (cy, cx),
                order=3,
                mode="reflect",
                prefilter=True,
            )

        if occlusion_sensor_idx is not None and occ_start <= k < occ_end:
            sx, sy, sw, sh = sensors[occlusion_sensor_idx].bbox_xywh
            canvas[sy : sy + sh, sx : sx + sw] = 252.0

        if noise_sigma > 0.0:
            canvas = canvas + rng.normal(0.0, noise_sigma, canvas.shape).astype(np.float32)

        frame_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
        frames_list.append(cv2.cvtColor(frame_u8, cv2.COLOR_GRAY2BGR))

    frames_arr = np.stack(frames_list)
    out_file: Path | None = None
    if output_path is not None:
        out_file = Path(output_path)
        write_video(out_file, frames_arr, int(round(fps)))

    return MultipointSyntheticScene(
        frames=frames_arr,
        timestamps_s=timestamps,
        sensors=sensors,
        ground_truth_px=total_truth,
        structural_truth_px=structural_truth,
        camera_shake_px=cam_shake,
        video_path=out_file,
    )


def generate_directional_edge_scene(
    *,
    edge_angle_deg: float = 30.0,
    wavelength_px: float = 18.0,
    fps: float = 60.0,
    duration_s: float = 2.0,
    frequency_hz: float = 6.0,
    normal_amplitude_px: float = 0.6,
    tangent_amplitude_px: float = 1.2,
    noise_sigma: float = 0.25,
    width: int = 240,
    height: int = 240,
    subset_size: int = 41,
    seed: int = 11,
) -> DirectionalEdgeScene:
    """Generate a 1D sinusoidal edge target shifted obliquely to test aperture tracking."""
    theta = math.radians(edge_angle_deg)
    nx, ny = math.cos(theta), math.sin(theta)
    tx, ty = -ny, nx
    k_wave = (2.0 * math.pi) / float(wavelength_px)

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    n_frames = max(2, int(round(fps * duration_s)))
    timestamps = np.arange(n_frames, dtype=np.float64) / float(fps)
    true_shift_2d = np.zeros((n_frames, 2), dtype=np.float64)
    expected_normal = np.zeros(n_frames, dtype=np.float64)
    frames_list: list[np.ndarray] = []

    for k in range(n_frames):
        t = float(timestamps[k])
        s_norm = normal_amplitude_px * math.sin(2.0 * math.pi * frequency_hz * t)
        s_tang = tangent_amplitude_px * math.sin(2.0 * math.pi * frequency_hz * t + 0.5)
        dx = s_norm * nx + s_tang * tx
        dy = s_norm * ny + s_tang * ty
        true_shift_2d[k, 0] = dx
        true_shift_2d[k, 1] = dy
        expected_normal[k] = s_norm

        phase = k_wave * ((xx - dx) * nx + (yy - dy) * ny)
        gray = 127.0 + 60.0 * np.sin(phase)
        if noise_sigma > 0.0:
            gray = gray + rng.normal(0.0, noise_sigma, gray.shape)
        frame_u8 = np.clip(gray, 0, 255).astype(np.uint8)
        frames_list.append(cv2.cvtColor(frame_u8, cv2.COLOR_GRAY2BGR))

    bx = (width - subset_size) // 2
    by = (height - subset_size) // 2
    spec = VirtualSensorSpec(
        sensor_id="edge_1d",
        label="1D Edge Sensor",
        role="TARGET",
        asset_id="synthetic_edge_asset",
        bbox_xywh=(bx, by, subset_size, subset_size),
        ref_center_px=(bx + subset_size / 2.0, by + subset_size / 2.0),
        tracker_algo="AUTO",
    )

    return DirectionalEdgeScene(
        frames=np.stack(frames_list),
        timestamps_s=timestamps,
        sensor=spec,
        normal_unit=(nx, ny),
        true_shift_2d_px=true_shift_2d,
        expected_normal_disp_px=expected_normal,
    )


def generate_occlusion_scene(
    *,
    fps: float = 60.0,
    duration_s: float = 2.0,
    occlusion_sensor_idx: int = 0,
    occlusion_frame_range: tuple[int, int] = (40, 50),
    seed: int = 99,
    output_path: str | Path | None = None,
) -> MultipointSyntheticScene:
    """Generate a 4-point ODS scene with a 10-frame occlusion bar over one target sensor."""
    return generate_multipoint_ods_video(
        mode_weights=(1.0, 0.3, -0.3, -1.0),
        fps=fps,
        duration_s=duration_s,
        frequency_hz=8.5,
        base_amplitude_px=0.5,
        occlusion_sensor_idx=occlusion_sensor_idx,
        occlusion_frame_range=occlusion_frame_range,
        seed=seed,
        output_path=output_path,
    )


@dataclass(frozen=True)
class TiltedPlaneMotionScene:
    """Synthetic tilted-plane scene with exact projective H and 4-quadrant mm motion."""

    timestamps_s: np.ndarray  # (T,)
    cal_image_points_px: np.ndarray  # (4, 2)
    cal_world_points_mm: np.ndarray  # (4, 2)
    true_homography_px_to_mm: np.ndarray  # (3, 3)
    quadrant_centers_px: np.ndarray  # (4, 2)
    quadrant_world_mm: np.ndarray  # (4, 2)
    quadrant_disp_px: np.ndarray  # (4, T, 2)
    quadrant_disp_mm: np.ndarray  # (4, T, 2)
    center_scalar_mm_per_px: float


@dataclass(frozen=True)
class CameraShakeMeshScene:
    """Synthetic multi-anchor camera-shake & roll trace for M2 ego-motion / parallax testing."""

    timestamps_s: np.ndarray  # (T,)
    sensors: list[VirtualSensorSpec]
    timeseries: VirtualSensorTimeSeries
    structural_truth_px: np.ndarray  # (M_target, T, 2)
    camera_shake_at_targets_px: np.ndarray  # (M_target, T, 2)
    target_indices: list[int]
    anchor_indices: list[int]


def generate_tilted_plane_motion(
    *,
    tilt_deg: float = 25.0,
    fps: float = 60.0,
    duration_s: float = 2.0,
    frequency_hz: float = 8.5,
    amplitude_mm: float = 0.25,
    width: int = 1280,
    height: int = 720,
    distance_mm: float = 800.0,
    focal_px: float = 1000.0,
) -> TiltedPlaneMotionScene:
    """Simulate a 25-deg tilted machine plane viewed by a pinhole camera across 4 quadrants."""
    theta = math.radians(tilt_deg)
    c, s = math.cos(theta), math.sin(theta)
    # Rotation around Y axis tilts left/right depth Z(X) = distance_mm - X * sin(tilt)
    r_mat = np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )
    k_mat = np.array(
        [
            [focal_px, 0.0, width / 2.0],
            [0.0, focal_px, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_vec = np.array([0.0, 0.0, float(distance_mm)], dtype=np.float64)
    h_mm_to_px = k_mat @ np.column_stack([r_mat[:, 0], r_mat[:, 1], t_vec])
    h_px_to_mm = np.linalg.inv(h_mm_to_px)
    h_px_to_mm /= h_px_to_mm[2, 2]

    def _proj(h_mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
        hom = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)]) @ h_mat.T
        return hom[:, :2] / hom[:, 2:3]

    cal_world = np.array(
        [[-160.0, -100.0], [160.0, -100.0], [160.0, 100.0], [-160.0, 100.0]],
        dtype=np.float64,
    )
    cal_img = _proj(h_mm_to_px, cal_world)

    quad_world = np.array(
        [[-130.0, -80.0], [130.0, -80.0], [130.0, 80.0], [-130.0, 80.0]],
        dtype=np.float64,
    )
    quad_px = _proj(h_mm_to_px, quad_world)

    n_frames = max(32, int(round(fps * duration_s)))
    timestamps = np.arange(n_frames, dtype=np.float64) / float(fps)
    disp_mm = np.zeros((4, n_frames, 2), dtype=np.float64)
    disp_px = np.zeros((4, n_frames, 2), dtype=np.float64)

    for q in range(4):
        phase = 0.35 * q
        dx_mm = amplitude_mm * np.sin(2.0 * math.pi * frequency_hz * timestamps + phase)
        dy_mm = 0.4 * amplitude_mm * np.cos(2.0 * math.pi * frequency_hz * timestamps + phase)
        disp_mm[q, :, 0] = dx_mm
        disp_mm[q, :, 1] = dy_mm
        shifted_world = quad_world[q][None, :] + disp_mm[q]
        disp_px[q] = _proj(h_mm_to_px, shifted_world) - quad_px[q][None, :]

    # Scalar mm/px at image center (cx, cy)
    uc, vc = width / 2.0, height / 2.0
    nx = h_px_to_mm[0, 0] * uc + h_px_to_mm[0, 1] * vc + h_px_to_mm[0, 2]
    ny = h_px_to_mm[1, 0] * uc + h_px_to_mm[1, 1] * vc + h_px_to_mm[1, 2]
    w_c = h_px_to_mm[2, 0] * uc + h_px_to_mm[2, 1] * vc + h_px_to_mm[2, 2]
    j_center = (1.0 / (w_c * w_c)) * np.array(
        [
            [h_px_to_mm[0, 0] * w_c - h_px_to_mm[2, 0] * nx, h_px_to_mm[0, 1] * w_c - h_px_to_mm[2, 1] * nx],
            [h_px_to_mm[1, 0] * w_c - h_px_to_mm[2, 0] * ny, h_px_to_mm[1, 1] * w_c - h_px_to_mm[2, 1] * ny],
        ],
        dtype=np.float64,
    )
    center_scalar = float(np.sqrt(0.5 * np.sum(j_center * j_center)))

    return TiltedPlaneMotionScene(
        timestamps_s=timestamps,
        cal_image_points_px=cal_img,
        cal_world_points_mm=cal_world,
        true_homography_px_to_mm=h_px_to_mm,
        quadrant_centers_px=quad_px,
        quadrant_world_mm=quad_world,
        quadrant_disp_px=disp_px,
        quadrant_disp_mm=disp_mm,
        center_scalar_mm_per_px=center_scalar,
    )


def generate_camera_shake_mesh_scene(
    *,
    mode: Literal["clean_coplanar", "contaminated_anchor", "parallax_trap"] = "clean_coplanar",
    fps: float = 60.0,
    duration_s: float = 3.0,
    roll_deg: float = 0.3,
    translation_amp_px: tuple[float, float] = (0.8, 0.5),
    target_vib_amp_px: float = 0.25,
    target_vib_freq_hz: float = 15.0,
    parallax_depth_scale: float = 0.72,
    n_anchors: int = 4,
    perspective_shake: tuple[float, float] = (0.0, 0.0),
    width: int = 640,
    height: int = 360,
    noise_sigma_px: float = 0.004,
    seed: int = 101,
) -> CameraShakeMeshScene:
    """Generate multi-anchor + 2-target VirtualSensorTimeSeries under controlled shake, roll & tilt."""
    rng = np.random.default_rng(seed)
    n_frames = max(48, int(round(fps * duration_s)))
    timestamps = np.arange(n_frames, dtype=np.float64) / float(fps)

    plane_rel: Literal["COPLANAR_VERIFIED", "UNKNOWN_DEPTH"] = (
        "UNKNOWN_DEPTH" if mode == "parallax_trap" else "COPLANAR_VERIFIED"
    )

    base_anchor_centers = [
        (60.0, 50.0),
        (width - 60.0, 50.0),
        (width - 60.0, height - 50.0),
        (60.0, height - 50.0),
        (width * 0.5, height * 0.25),
        (width * 0.5, height * 0.75),
        (width * 0.25, height * 0.5),
        (width * 0.75, height * 0.5),
    ]
    eff_n_anchors = max(1, min(len(base_anchor_centers), int(n_anchors)))
    anchor_centers = base_anchor_centers[:eff_n_anchors]
    target_centers = [(width * 0.35, height * 0.5), (width * 0.65, height * 0.5)]

    sensors: list[VirtualSensorSpec] = []
    for i, (cx, cy) in enumerate(target_centers):
        sensors.append(
            VirtualSensorSpec(
                sensor_id=f"target_{i}",
                label=f"Target {i}",
                role="TARGET",
                asset_id="shake_mesh_asset",
                bbox_xywh=(int(cx - 20), int(cy - 20), 41, 41),
                ref_center_px=(float(cx), float(cy)),
                plane_relation="COPLANAR_VERIFIED",
            )
        )
    for i, (cx, cy) in enumerate(anchor_centers):
        sensors.append(
            VirtualSensorSpec(
                sensor_id=f"anchor_{i}",
                label=f"Anchor {i}",
                role="STATIC_ANCHOR",
                asset_id="shake_mesh_asset",
                bbox_xywh=(int(cx - 20), int(cy - 20), 41, 41),
                ref_center_px=(float(cx), float(cy)),
                plane_relation=plane_rel,
            )
        )

    m_total = len(sensors)
    raw_px = np.zeros((m_total, n_frames, 2), dtype=np.float32)
    zncc = np.full((m_total, n_frames), 0.99, dtype=np.float32)
    valid_mask = np.ones((m_total, n_frames), dtype=bool)
    structural_truth = np.zeros((len(target_centers), n_frames, 2), dtype=np.float64)
    cam_at_targets = np.zeros((len(target_centers), n_frames, 2), dtype=np.float64)

    img_cx, img_cy = width / 2.0, height / 2.0
    max_roll_rad = math.radians(roll_deg)

    for k, t in enumerate(timestamps):
        tx_cam = translation_amp_px[0] * math.sin(2.0 * math.pi * 1.1 * t)
        ty_cam = translation_amp_px[1] * math.cos(2.0 * math.pi * 0.85 * t)
        theta = max_roll_rad * math.sin(2.0 * math.pi * 1.7 * t)
        c_t, s_t = math.cos(theta), math.sin(theta)
        px_proj = perspective_shake[0] * math.sin(2.0 * math.pi * 1.3 * t)
        py_proj = perspective_shake[1] * math.cos(2.0 * math.pi * 1.5 * t)

        def _ego_at(px: float, py: float, depth_scale: float = 1.0) -> tuple[float, float]:
            rx, ry = px - img_cx, py - img_cy
            dx_c = c_t * rx - s_t * ry + tx_cam * depth_scale
            dy_c = s_t * rx + c_t * ry + ty_cam * depth_scale
            denom = max(0.5, 1.0 + px_proj * dx_c + py_proj * dy_c)
            nx = img_cx + dx_c / denom
            ny = img_cy + dy_c / denom
            return (nx - px, ny - py)

        # Targets (indices 0, 1)
        for ti, (cx, cy) in enumerate(target_centers):
            ex, ey = _ego_at(cx, cy, depth_scale=1.0)
            cam_at_targets[ti, k, 0] = ex
            cam_at_targets[ti, k, 1] = ey
            vx = target_vib_amp_px * math.sin(2.0 * math.pi * target_vib_freq_hz * t + 0.4 * ti)
            vy = 0.3 * target_vib_amp_px * math.cos(2.0 * math.pi * target_vib_freq_hz * t + 0.4 * ti)
            structural_truth[ti, k, 0] = vx
            structural_truth[ti, k, 1] = vy
            raw_px[ti, k, 0] = np.float32(ex + vx + rng.normal(0.0, noise_sigma_px))
            raw_px[ti, k, 1] = np.float32(ey + vy + rng.normal(0.0, noise_sigma_px))

        # Anchors (indices 2..5)
        for ai, (cx, cy) in enumerate(anchor_centers):
            d_scale = float(parallax_depth_scale) if mode == "parallax_trap" else 1.0
            ex, ey = _ego_at(cx, cy, depth_scale=d_scale)
            contam_x = 0.0
            contam_y = 0.0
            if mode == "contaminated_anchor" and ai == 3:
                contam_x = 0.35 * math.sin(2.0 * math.pi * target_vib_freq_hz * t)
                contam_y = 0.12 * math.cos(2.0 * math.pi * target_vib_freq_hz * t)
            raw_px[2 + ai, k, 0] = np.float32(ex + contam_x + rng.normal(0.0, noise_sigma_px))
            raw_px[2 + ai, k, 1] = np.float32(ey + contam_y + rng.normal(0.0, noise_sigma_px))

    dummy_score = TextureScore(
        classification=TEXTURE_ICGN_2D,
        dof_mode="2D_FULL",
        lambda_1=25000.0,
        lambda_2=22000.0,
        kappa=1.14,
        sssig=47000.0,
        saturation_fraction=0.0,
        e1=(1.0, 0.0),
        e2=(0.0, 1.0),
        unobservable_axis_reason=None,
        tau_1d=2102.5,
        tau_2d=2102.5,
    )
    ts = VirtualSensorTimeSeries(
        timestamps_s=timestamps,
        sensor_ids=[s.sensor_id for s in sensors],
        roles=[s.role for s in sensors],
        raw_px=raw_px,
        zncc=zncc,
        valid_mask=valid_mask,
        dof_mode=["2D_FULL"] * m_total,
        valid_axis=[None] * m_total,
        texture_scores=[dummy_score] * m_total,
        resolved_bboxes_xywh=[s.bbox_xywh for s in sensors],
        unobservable_axis_reasons=[None] * m_total,
    )

    return CameraShakeMeshScene(
        timestamps_s=timestamps,
        sensors=sensors,
        timeseries=ts,
        structural_truth_px=structural_truth,
        camera_shake_at_targets_px=cam_at_targets,
        target_indices=[0, 1],
        anchor_indices=list(range(2, m_total)),
    )
