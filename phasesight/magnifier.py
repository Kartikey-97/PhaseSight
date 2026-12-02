"""Quarantined AI-guided band-selective motion magnification for visual mode-shape inspection.

Strict measurement firewall:
- Never modifies tracker displacements or Welch PSD arrays in `tracker.py` or `analysis.py`.
- Stabilizes camera shake first via `PhaseCorrelationTracker` anchor shifts before bandpass magnification.
- Uses a 3-level Laplacian pyramid (skipping finest grain level L0, magnifying mid-spatial L1 & L2)
  with a zero-phase 2nd-order Butterworth filter and soft tanh residual saturation (`max_delta=38.0`).
- Renders side-by-side Anchor-Stabilized Original vs. Magnified animated WebP for universal browser playback.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import math
from pathlib import Path
import time
from typing import Sequence

import cv2
import numpy as np
from PIL import Image
from scipy import signal

from .tracker import PhaseCorrelationTracker, ROI


QUARANTINE_DISCLOSURE = (
    "Visualization only: side-by-side motion magnification is strictly quarantined from "
    "displacement tracking, Welch PSD computation, and baseline Z-score alerts."
)


@dataclass(frozen=True)
class MagnificationResult:
    """Encoded animated visual comparison payload returned by `magnify_video_roi`."""

    media_data_url: str
    mime_type: str
    target_freq_hz: float
    harmonic_order: int
    gain: float
    frames_rendered: int
    render_ms: float
    stabilized: bool
    quarantine_note: str = QUARANTINE_DISCLOSURE
    webp_bytes: bytes = b""


def _compute_band_limits(target_freq_hz: float, fps: float) -> tuple[float, float]:
    """Validate Nyquist margin (<= 0.43 * fps) and compute stable bandpass cutoffs."""
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("Sampling FPS must be finite and positive.")
    if not np.isfinite(target_freq_hz) or target_freq_hz <= 0.0:
        raise ValueError("Target magnification frequency must be positive.")

    max_band_hz = 0.43 * float(fps)
    if float(target_freq_hz) > max_band_hz:
        raise ValueError(
            f"Requested {target_freq_hz:.2f} Hz exceeds safe magnification limit 0.43 * FPS ({max_band_hz:.2f} Hz)."
        )

    f_lo = max(0.8, 0.85 * float(target_freq_hz))
    f_hi = min(max_band_hz, 1.15 * float(target_freq_hz))
    # Guarantee a valid positive-width bandpass even near lower/upper frequency clamps
    if f_hi <= f_lo + 0.25:
        center = min(max(float(target_freq_hz), 1.0), max_band_hz - 0.15)
        f_lo = max(0.5, center - 0.5)
        f_hi = min(0.45 * float(fps), center + 0.5)
    if f_hi <= f_lo:
        raise ValueError(
            f"Unable to form valid bandpass filter around {target_freq_hz:.2f} Hz at {fps:.1f} FPS."
        )
    return float(f_lo), float(f_hi)


def _fit_work_dimensions(width: int, height: int, max_width: int = 224) -> tuple[int, int]:
    """Scale ROI cleanly to max_width while snapping dimensions to multiples of 8 for 3-level pyramid."""
    scale = min(1.0, float(max_width) / float(max(width, 1)))
    w = max(32, int(round(width * scale)))
    h = max(32, int(round(height * scale)))
    # Multiple of 8 ensures 3 pyrDown/pyrUp levels round-trip exact dimensions without shape mismatch
    w = max(32, ((w + 4) // 8) * 8)
    h = max(32, ((h + 4) // 8) * 8)
    return w, h


def _stabilize_target_crops(
    frames: Sequence[np.ndarray],
    target_roi: ROI,
    anchor_roi: ROI | None,
    *,
    anchor_shifts: Sequence[tuple[float, float]] | None = None,
    pad_px: int = 16,
    max_work_width: int = 224,
) -> tuple[np.ndarray, bool, int, int]:
    """Track anchor motion cleanly (or reuse precomputed shifts) and extract stabilized BGR ROI crops."""
    if len(frames) < 8:
        raise ValueError("At least 8 frames are required for temporal motion magnification.")

    f0 = frames[0]
    frame_h, frame_w = f0.shape[:2]
    target_roi.validate((frame_h, frame_w), name="target_roi")

    stabilized = False
    shifts_arr = np.zeros((len(frames), 2), dtype=np.float32)

    if anchor_shifts is not None and len(anchor_shifts) >= len(frames):
        for idx in range(len(frames)):
            dx_val, dy_val = anchor_shifts[idx]
            if np.isfinite(dx_val) and np.isfinite(dy_val):
                shifts_arr[idx, 0] = float(dx_val)
                shifts_arr[idx, 1] = float(dy_val)
        stabilized = True
    elif anchor_roi is not None:
        anchor_roi.validate((frame_h, frame_w), name="anchor_roi")
        tracker = PhaseCorrelationTracker(
            f0,
            target_roi,
            anchor_roi,
            grid_size=1,
            subpixel_method="upsampled_zncc",
            upsample_factor=100,
        )
        for idx in range(1, len(frames)):
            sample = tracker.process(frames[idx], timestamp_s=float(idx))
            if np.isfinite(sample.anchor_dx_px) and np.isfinite(sample.anchor_dy_px):
                shifts_arr[idx, 0] = float(sample.anchor_dx_px)
                shifts_arr[idx, 1] = float(sample.anchor_dy_px)
        stabilized = True

    pad = int(max(0, pad_px))
    crop_w = int(target_roi.width + 2 * pad)
    crop_h = int(target_roi.height + 2 * pad)
    x_origin = float(target_roi.x - pad)
    y_origin = float(target_roi.y - pad)

    stabilized_crops = np.empty((len(frames), crop_h, crop_w, 3), dtype=np.uint8)
    for idx, frame in enumerate(frames):
        bgr = (
            cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if frame.ndim == 2
            else frame[:, :, :3]
        )
        dx_a = float(shifts_arr[idx, 0])
        dy_a = float(shifts_arr[idx, 1])
        # Anchor shifted +dx in frame[idx]; inverse translation shifts frame back by -dx_a
        mat = np.array(
            [
                [1.0, 0.0, -(x_origin + dx_a)],
                [0.0, 1.0, -(y_origin + dy_a)],
            ],
            dtype=np.float32,
        )
        stabilized_crops[idx] = cv2.warpAffine(
            bgr,
            mat,
            (crop_w, crop_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    work_w, work_h = _fit_work_dimensions(crop_w, crop_h, max_width=max_work_width)
    if work_w != crop_w or work_h != crop_h:
        resized = np.empty((len(frames), work_h, work_w, 3), dtype=np.uint8)
        for idx in range(len(frames)):
            resized[idx] = cv2.resize(
                stabilized_crops[idx], (work_w, work_h), interpolation=cv2.INTER_AREA
            )
    else:
        resized = stabilized_crops

    pad_w = max(2, int(round(pad * (work_w / float(crop_w)))))
    pad_h = max(2, int(round(pad * (work_h / float(crop_h)))))
    return resized, stabilized, pad_w, pad_h


def magnify_motion_frames(
    frames: Sequence[np.ndarray],
    target_roi: ROI,
    anchor_roi: ROI | None,
    *,
    fps: float,
    target_freq_hz: float,
    harmonic_order: int = 1,
    gain: float = 20.0,
    max_delta_y: float = 38.0,
    max_output_frames: int = 36,
    anchor_shifts: Sequence[tuple[float, float]] | None = None,
) -> MagnificationResult:
    """Apply anchor-stabilized Laplacian-pyramid bandpass magnification and encode animated WebP."""
    t_start = time.perf_counter()
    gain_val = float(gain)
    if not np.isfinite(gain_val) or gain_val <= 0.0:
        raise ValueError("Magnification gain must be positive.")

    f_lo, f_hi = _compute_band_limits(float(target_freq_hz), float(fps))
    roi_bgr, stabilized, pad_w, pad_h = _stabilize_target_crops(
        frames, target_roi, anchor_roi, anchor_shifts=anchor_shifts
    )

    n_frames, work_h, work_w, _ = roi_bgr.shape
    ycrcb = np.empty((n_frames, work_h, work_w, 3), dtype=np.float32)
    l1_stack = np.empty((n_frames, work_h // 2, work_w // 2), dtype=np.float32)
    l2_stack = np.empty((n_frames, work_h // 4, work_w // 4), dtype=np.float32)

    for idx in range(n_frames):
        conv = cv2.cvtColor(roi_bgr[idx], cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycrcb[idx] = conv
        g0 = conv[:, :, 0]
        g1 = cv2.pyrDown(g0)
        g2 = cv2.pyrDown(g1)
        g3 = cv2.pyrDown(g2)
        # Skip L0 (finest noise level); retain L1 & L2 mid-spatial structure bands
        l1_stack[idx] = g1 - cv2.pyrUp(g2)
        l2_stack[idx] = g2 - cv2.pyrUp(g3)

    sos = signal.butter(2, [f_lo, f_hi], btype="bandpass", fs=float(fps), output="sos")
    padlen = min(15, max(0, (n_frames // 3) - 1))

    l1_zero = l1_stack - np.mean(l1_stack, axis=0, keepdims=True)
    l2_zero = l2_stack - np.mean(l2_stack, axis=0, keepdims=True)
    bp_l1 = signal.sosfiltfilt(sos, l1_zero, axis=0, padtype="even", padlen=padlen)
    bp_l2 = signal.sosfiltfilt(sos, l2_zero, axis=0, padtype="even", padlen=padlen)

    # Trim reflective border padding back to exact stabilized ROI viewport
    y_sl = slice(pad_h, work_h - pad_h) if (work_h - 2 * pad_h) >= 24 else slice(None)
    x_sl = slice(pad_w, work_w - pad_w) if (work_w - 2 * pad_w) >= 24 else slice(None)

    view_h = (y_sl.stop - y_sl.start) if y_sl != slice(None) else work_h
    view_w = (x_sl.stop - x_sl.start) if x_sl != slice(None) else work_w

    # Decimate rendered WebP frames cleanly so high-FPS (500 Hz) & 60 Hz clips play smoothly
    step = max(1, int(math.ceil(n_frames / float(max(12, max_output_frames)))))
    out_indices = list(range(0, n_frames, step))

    # Measure normalized instantaneous temporal envelope for subtle synchronized border cue
    env_energy = np.sqrt(
        np.mean(bp_l1 ** 2, axis=(1, 2)) + np.mean(bp_l2 ** 2, axis=(1, 2)) + 1e-12
    )
    env_norm = env_energy / max(float(np.max(env_energy)), 1e-6)

    display_w = max(168, min(216, view_w if view_w >= 168 else int(round(view_w * 2.2))))
    display_h = max(132, int(round(display_w * (view_h / float(max(view_w, 1))))))

    header_h = 24
    border_pad = 3
    divider_w = 4
    canvas_w = (display_w * 2) + divider_w + (border_pad * 4)
    canvas_h = header_h + display_h + (border_pad * 2)

    pil_frames: list[Image.Image] = []
    interp_vis = cv2.INTER_CUBIC if display_w > view_w else cv2.INTER_AREA
    harm_tag = f"{harmonic_order}X" if harmonic_order in (1, 2, 3, 4) else "BAND"

    for idx in out_indices:
        mag_res = cv2.pyrUp(bp_l1[idx]) + cv2.pyrUp(cv2.pyrUp(bp_l2[idx]))
        safe_delta = float(max_delta_y) * np.tanh((gain_val * mag_res) / float(max_delta_y))

        mag_ycrcb = ycrcb[idx].copy()
        mag_ycrcb[:, :, 0] = np.clip(mag_ycrcb[:, :, 0] + safe_delta, 0.0, 255.0)
        mag_bgr = cv2.cvtColor(mag_ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)

        orig_crop = roi_bgr[idx, y_sl, x_sl]
        mag_crop = mag_bgr[y_sl, x_sl]

        orig_vis = cv2.resize(orig_crop, (display_w, display_h), interpolation=interp_vis)
        mag_vis = cv2.resize(mag_crop, (display_w, display_h), interpolation=interp_vis)

        canvas = np.full((canvas_h, canvas_w, 3), (11, 15, 23), dtype=np.uint8)

        # Left pane border (muted slate)
        lx0, ly0 = border_pad, header_h + border_pad
        cv2.rectangle(
            canvas,
            (lx0 - 1, ly0 - 1),
            (lx0 + display_w, ly0 + display_h),
            (58, 72, 92),
            1,
        )
        canvas[ly0 : ly0 + display_h, lx0 : lx0 + display_w] = orig_vis

        # Right pane pulsing border (BGR cyan/amber glow synced with instantaneous mode energy)
        pulse = float(env_norm[idx])
        rx0 = (border_pad * 3) + display_w + divider_w
        border_bgr = (
            int(round(120 + 118 * pulse)),
            int(round(145 + 66 * pulse)),
            int(round(20 + 14 * pulse)),
        )
        cv2.rectangle(
            canvas,
            (rx0 - 2, ly0 - 2),
            (rx0 + display_w + 1, ly0 + display_h + 1),
            border_bgr,
            2,
        )
        canvas[ly0 : ly0 + display_h, rx0 : rx0 + display_w] = mag_vis

        # Clean header strip above imagery
        left_label = "ORIGINAL (ANCHOR-STABILIZED)" if stabilized else "ORIGINAL ROI"
        right_label = f"{gain_val:.0f}X MAGNIFIED @ {target_freq_hz:.1f} Hz ({harm_tag})"
        cv2.putText(
            canvas,
            left_label,
            (lx0, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (180, 196, 214),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            right_label,
            (rx0, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (238, 211, 34),  # BGR #22D3EE cyan
            1,
            cv2.LINE_AA,
        )

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb))

    # ~18 fps human viewing cadence regardless of 60 Hz or 500 Hz input capture
    frame_duration_ms = 55
    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=pil_frames[1:],
        duration=frame_duration_ms,
        loop=0,
        lossless=False,
        quality=78,
        method=0,
    )
    webp_bytes = buf.getvalue()
    data_url = f"data:image/webp;base64,{base64.b64encode(webp_bytes).decode('ascii')}"
    render_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return MagnificationResult(
        media_data_url=data_url,
        mime_type="image/webp",
        target_freq_hz=round(float(target_freq_hz), 3),
        harmonic_order=int(harmonic_order),
        gain=float(gain_val),
        frames_rendered=len(pil_frames),
        render_ms=render_ms,
        stabilized=stabilized,
        quarantine_note=QUARANTINE_DISCLOSURE,
        webp_bytes=webp_bytes,
    )


def magnify_video_roi(
    video_path: str | Path,
    target_roi: ROI,
    anchor_roi: ROI | None,
    *,
    target_freq_hz: float,
    harmonic_order: int = 1,
    fps_override: float | None = None,
    gain: float = 20.0,
    max_frames: int = 120,
    anchor_shifts: Sequence[tuple[float, float]] | None = None,
) -> MagnificationResult:
    """Read up to `max_frames` from `video_path` and produce an anchor-stabilized WebP loop."""
    v_path = Path(video_path)
    if not v_path.is_file():
        raise FileNotFoundError(f"Video file not found: {v_path}")

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {v_path}")

    try:
        fps = (
            float(fps_override)
            if fps_override is not None and np.isfinite(fps_override) and fps_override > 0
            else float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        )
        if not np.isfinite(fps) or fps <= 0 or fps > 1000.0:
            raise ValueError("Could not determine valid video FPS; supply fps_override explicitly.")

        # Validate Nyquist guard BEFORE decoding frames
        _compute_band_limits(float(target_freq_hz), fps)

        frames: list[np.ndarray] = []
        limit = max(8, int(max_frames))
        while len(frames) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    return magnify_motion_frames(
        frames,
        target_roi,
        anchor_roi,
        fps=fps,
        target_freq_hz=float(target_freq_hz),
        harmonic_order=harmonic_order,
        gain=gain,
        anchor_shifts=anchor_shifts,
    )
