from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Sequence

import cv2
import numpy as np


SUPPORTED_SUBPIXEL_METHODS = ("upsampled_zncc", "phase_correlate")


@dataclass(frozen=True)
class _ZnccKernel:
    """Cached 1D DFT upsampling kernels for two-stage Guizar-Sicairos registration."""

    height: int
    width: int
    upsample_factor: int
    ky: np.ndarray
    kx: np.ndarray
    g1: np.ndarray
    ker_y1: np.ndarray
    ker_x1: np.ndarray
    g2: np.ndarray
    ker_y2: np.ndarray
    ker_x2: np.ndarray


@lru_cache(maxsize=32)
def _get_zncc_kernel(height: int, width: int, upsample_factor: int) -> _ZnccKernel:
    """Build or retrieve cached two-stage Guizar-Sicairos DFT upsampling matrices."""
    ky = np.fft.fftfreq(height).astype(np.float32)
    kx = np.fft.fftfreq(width).astype(np.float32)

    g1 = np.linspace(-0.7, 0.7, 15, dtype=np.float32)
    ker_y1 = np.exp(2j * math.pi * g1[:, None] * ky[None, :]).astype(np.complex64)
    ker_x1 = np.exp(2j * math.pi * kx[:, None] * g1[None, :]).astype(np.complex64)

    n_fine = max(3, int(round(0.20 * upsample_factor)) + 1)
    g2 = np.linspace(-0.10, 0.10, n_fine, dtype=np.float32)
    ker_y2 = np.exp(2j * math.pi * g2[:, None] * ky[None, :]).astype(np.complex64)
    ker_x2 = np.exp(2j * math.pi * kx[:, None] * g2[None, :]).astype(np.complex64)

    return _ZnccKernel(
        height=height,
        width=width,
        upsample_factor=upsample_factor,
        ky=ky,
        kx=kx,
        g1=g1,
        ker_y1=ker_y1,
        ker_x1=ker_x1,
        g2=g2,
        ker_y2=ker_y2,
        ker_x2=ker_x2,
    )


@dataclass(frozen=True)
class ROI:
    """A rectangular region in x, y, width, height order."""

    x: int
    y: int
    width: int
    height: int

    def validate(self, frame_shape: Sequence[int], *, name: str) -> None:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if self.width < 32 or self.height < 32:
            raise ValueError(f"{name} must be at least 32x32 pixels")
        if self.x < 0 or self.y < 0 or self.x + self.width > w or self.y + self.height > h:
            raise ValueError(f"{name} lies outside the frame dimensions {w}x{h}")

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y + self.height, self.x : self.x + self.width]


@dataclass(frozen=True)
class MotionSample:
    timestamp_s: float
    target_dx_px: float
    target_dy_px: float
    anchor_dx_px: float
    anchor_dy_px: float
    relative_dx_px: float
    relative_dy_px: float
    target_response: float
    anchor_response: float
    valid: bool = True
    rejection_reason: str | None = None
    valid_patch_ratio: float = 1.0


FrameTrackingResult = MotionSample


def _compute_subgrid_boxes(
    width: int, height: int, grid_size: int
) -> list[tuple[int, int, int, int]]:
    """Subdivide an ROI into grid_size x grid_size tiles with ~25% overlap."""
    if grid_size <= 1:
        return [(0, height, 0, width)]

    tile_w = max(16, min(width, int(round(width / (1.0 + 0.75 * (grid_size - 1))))))
    tile_h = max(16, min(height, int(round(height / (1.0 + 0.75 * (grid_size - 1))))))

    xs = [int(round(v)) for v in np.linspace(0, max(0, width - tile_w), grid_size)]
    ys = [int(round(v)) for v in np.linspace(0, max(0, height - tile_h), grid_size)]

    boxes: list[tuple[int, int, int, int]] = []
    for y0 in ys:
        y1 = min(height, y0 + tile_h)
        for x0 in xs:
            x1 = min(width, x0 + tile_w)
            boxes.append((y0, y1, x0, x1))
    return boxes


@dataclass
class _KeyframeChannelState:
    ref: np.ndarray
    ref_norm: np.ndarray
    offset_x: float = 0.0
    offset_y: float = 0.0
    frames_since_keyframe: int = 0
    ref_fft_conj: np.ndarray | None = None
    ref_win_energy: float = 0.0

    def reset(self, new_ref: np.ndarray, new_ref_norm: np.ndarray) -> None:
        self.ref = new_ref
        self.ref_norm = new_ref_norm
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.frames_since_keyframe = 0
        self.ref_fft_conj = None
        self.ref_win_energy = 0.0


def _prepare_zncc_reference(channel: _KeyframeChannelState, window: np.ndarray) -> None:
    """Precompute Hann-windowed zero-mean FFT conjugate reference and energy."""
    rw = channel.ref_norm.astype(np.float32, copy=False) * window
    rw = rw - float(np.mean(rw))
    channel.ref_win_energy = float(np.sum(rw * rw))
    channel.ref_fft_conj = np.conj(np.fft.fft2(rw)).astype(np.complex64)


def _estimate_upsampled_zncc(
    channel: _KeyframeChannelState,
    norm_crop: np.ndarray,
    window: np.ndarray,
    upsample_factor: int,
) -> tuple[float, float, float]:
    """Estimate sub-pixel shift via two-stage Guizar-Sicairos DFT upsampled ZNCC."""
    if channel.ref_fft_conj is None:
        _prepare_zncc_reference(channel, window)

    cw = norm_crop.astype(np.float32, copy=False) * window
    cw = cw - float(np.mean(cw))
    cur_energy = float(np.sum(cw * cw))
    denom = math.sqrt(channel.ref_win_energy * cur_energy)
    if denom <= 1e-12 or channel.ref_fft_conj is None:
        return 0.0, 0.0, 0.0

    h, w = norm_crop.shape[:2]
    kernel = _get_zncc_kernel(h, w, upsample_factor)

    cc_spec = np.fft.fft2(cw).astype(np.complex64) * channel.ref_fft_conj
    cc_coarse = np.fft.ifft2(cc_spec).real
    iy, ix = divmod(int(np.argmax(cc_coarse)), w)
    ry0 = iy if iy <= h // 2 else iy - h
    rx0 = ix if ix <= w // 2 else ix - w

    sy1 = np.exp(2j * math.pi * kernel.ky * ry0).astype(np.complex64)[:, None]
    sx1 = np.exp(2j * math.pi * kernel.kx * rx0).astype(np.complex64)[None, :]
    cc1 = (kernel.ker_y1 @ (cc_spec * sy1 * sx1) @ kernel.ker_x1).real
    s1y, s1x = divmod(int(np.argmax(cc1)), len(kernel.g1))
    ry1 = ry0 + float(kernel.g1[s1y])
    rx1 = rx0 + float(kernel.g1[s1x])

    sy2 = np.exp(2j * math.pi * kernel.ky * ry1).astype(np.complex64)[:, None]
    sx2 = np.exp(2j * math.pi * kernel.kx * rx1).astype(np.complex64)[None, :]
    cc2 = (kernel.ker_y2 @ (cc_spec * sy2 * sx2) @ kernel.ker_x2).real / float(h * w)
    s2y, s2x = divmod(int(np.argmax(cc2)), len(kernel.g2))
    peak_val = float(cc2[s2y, s2x])

    dx = float(rx1 + kernel.g2[s2x])
    dy = float(ry1 + kernel.g2[s2y])
    resp = float(np.clip(peak_val / denom, 0.0, 1.0))
    return dx, dy, resp


class PhaseCorrelationTracker:
    """Measure target translation relative to a static anchor ROI.

    This is deliberately a translation-only MVP. It does not estimate rotation,
    perspective change, or a calibrated physical displacement in millimetres.
    """

    def __init__(
        self,
        first_frame: np.ndarray,
        target_roi: ROI,
        anchor_roi: ROI,
        *,
        min_texture_std: float = 2.0,
        min_response: float = 0.15,
        adaptive_keyframe: bool = False,
        keyframe_interval: int = 300,
        grid_size: int = 1,
        subpixel_method: str = "upsampled_zncc",
        upsample_factor: int = 100,
    ) -> None:
        gray = to_gray_float(first_frame)
        target_roi.validate(gray.shape, name="target_roi")
        anchor_roi.validate(gray.shape, name="anchor_roi")
        if _rectangles_overlap(target_roi, anchor_roi):
            raise ValueError("Target ROI and anchor ROI should not overlap")

        grid_val = int(grid_size)
        if grid_val < 1:
            raise ValueError("grid_size must be >= 1")
        if subpixel_method not in SUPPORTED_SUBPIXEL_METHODS:
            raise ValueError(
                f"Unsupported subpixel_method '{subpixel_method}'. "
                f"Expected one of {SUPPORTED_SUBPIXEL_METHODS}."
            )
        usfac_val = int(upsample_factor)
        if usfac_val < 10:
            raise ValueError("upsample_factor must be >= 10")

        self.target_roi = target_roi
        self.anchor_roi = anchor_roi
        self.min_texture_std = float(min_texture_std)
        if self.min_texture_std <= 0:
            raise ValueError("min_texture_std must be > 0")
        self.min_response = float(min_response)
        self.adaptive_keyframe = bool(adaptive_keyframe)
        self.keyframe_interval = max(1, int(keyframe_interval))
        self.grid_size = grid_val
        self.subpixel_method = str(subpixel_method)
        self.upsample_factor = usfac_val
        self.keyframe_updates: int = 0
        self._frame_shape: tuple[int, ...] | None = gray.shape
        self._target_ref = np.ascontiguousarray(target_roi.crop(gray))
        self._anchor_ref = np.ascontiguousarray(anchor_roi.crop(gray))

        target_ref_std = float(np.std(self._target_ref))
        anchor_ref_std = float(np.std(self._anchor_ref))
        if target_ref_std < self.min_texture_std:
            raise ValueError(
                f"Target ROI lacks visible texture in reference frame (std={target_ref_std:.2f} < {self.min_texture_std:.1f})"
            )
        if anchor_ref_std < self.min_texture_std:
            raise ValueError(
                f"Anchor ROI lacks visible texture in reference frame (std={anchor_ref_std:.2f} < {self.min_texture_std:.1f})"
            )

        self._target_ref_norm = _normalise_patch(self._target_ref)
        self._anchor_ref_norm = _normalise_patch(self._anchor_ref)
        self._init_channel_grids()

    @classmethod
    def from_patches(
        cls,
        target_patch: np.ndarray,
        anchor_patch: np.ndarray,
        target_roi: ROI,
        anchor_roi: ROI,
        *,
        frame_shape: tuple[int, int] | None = None,
        min_texture_std: float = 2.0,
        min_response: float = 0.15,
        adaptive_keyframe: bool = False,
        keyframe_interval: int = 300,
        grid_size: int = 1,
        subpixel_method: str = "upsampled_zncc",
        upsample_factor: int = 100,
    ) -> "PhaseCorrelationTracker":
        """Initialize tracker directly from target and anchor image patches."""
        if min_texture_std <= 0:
            raise ValueError("min_texture_std must be > 0")
        grid_val = int(grid_size)
        if grid_val < 1:
            raise ValueError("grid_size must be >= 1")
        if subpixel_method not in SUPPORTED_SUBPIXEL_METHODS:
            raise ValueError(
                f"Unsupported subpixel_method '{subpixel_method}'. "
                f"Expected one of {SUPPORTED_SUBPIXEL_METHODS}."
            )
        usfac_val = int(upsample_factor)
        if usfac_val < 10:
            raise ValueError("upsample_factor must be >= 10")
        if target_roi.width < 32 or target_roi.height < 32:
            raise ValueError("target_roi must be at least 32x32 pixels")
        if anchor_roi.width < 32 or anchor_roi.height < 32:
            raise ValueError("anchor_roi must be at least 32x32 pixels")

        if frame_shape is not None:
            target_roi.validate(frame_shape, name="target_roi")
            anchor_roi.validate(frame_shape, name="anchor_roi")

        if _rectangles_overlap(target_roi, anchor_roi):
            raise ValueError("Target ROI and anchor ROI should not overlap")

        target_gray = to_gray_float(target_patch)
        anchor_gray = to_gray_float(anchor_patch)

        expected_target_shape = (target_roi.height, target_roi.width)
        expected_anchor_shape = (anchor_roi.height, anchor_roi.width)
        if target_gray.shape != expected_target_shape:
            raise ValueError(
                f"Target patch dimensions {target_gray.shape} do not match target_roi {expected_target_shape}"
            )
        if anchor_gray.shape != expected_anchor_shape:
            raise ValueError(
                f"Anchor patch dimensions {anchor_gray.shape} do not match anchor_roi {expected_anchor_shape}"
            )

        if not np.all(np.isfinite(target_gray)):
            raise ValueError("Target patch contains non-finite values")
        if not np.all(np.isfinite(anchor_gray)):
            raise ValueError("Anchor patch contains non-finite values")

        target_std = float(np.std(target_gray))
        anchor_std = float(np.std(anchor_gray))
        if target_std < min_texture_std:
            raise ValueError(
                f"Target ROI lacks visible texture in reference frame (std={target_std:.2f} < {min_texture_std:.1f})"
            )
        if anchor_std < min_texture_std:
            raise ValueError(
                f"Anchor ROI lacks visible texture in reference frame (std={anchor_std:.2f} < {min_texture_std:.1f})"
            )

        tracker = cls.__new__(cls)
        tracker.target_roi = target_roi
        tracker.anchor_roi = anchor_roi
        tracker.min_texture_std = float(min_texture_std)
        tracker.min_response = float(min_response)
        tracker.adaptive_keyframe = bool(adaptive_keyframe)
        tracker.keyframe_interval = max(1, int(keyframe_interval))
        tracker.grid_size = grid_val
        tracker.subpixel_method = str(subpixel_method)
        tracker.upsample_factor = usfac_val
        tracker.keyframe_updates = 0
        tracker._frame_shape = tuple(frame_shape) if frame_shape is not None else None
        tracker._target_ref = np.ascontiguousarray(target_gray)
        tracker._anchor_ref = np.ascontiguousarray(anchor_gray)
        tracker._target_ref_norm = _normalise_patch(tracker._target_ref)
        tracker._anchor_ref_norm = _normalise_patch(tracker._anchor_ref)
        tracker._init_channel_grids()
        return tracker

    def _init_channel_grids(self) -> None:
        """Initialize single-patch or multi-patch sub-grid states and Hanning windows."""
        self._target_kf = _KeyframeChannelState(
            ref=self._target_ref, ref_norm=self._target_ref_norm
        )
        self._anchor_kf = _KeyframeChannelState(
            ref=self._anchor_ref, ref_norm=self._anchor_ref_norm
        )
        self._target_window = cv2.createHanningWindow(
            (self.target_roi.width, self.target_roi.height), cv2.CV_32F
        )
        self._anchor_window = cv2.createHanningWindow(
            (self.anchor_roi.width, self.anchor_roi.height), cv2.CV_32F
        )

        self._target_effective_grid = (
            self.grid_size
            if (
                self.grid_size > 1
                and self.target_roi.width >= self.grid_size * 24
                and self.target_roi.height >= self.grid_size * 24
            )
            else 1
        )
        self._anchor_effective_grid = (
            self.grid_size
            if (
                self.grid_size > 1
                and self.anchor_roi.width >= self.grid_size * 24
                and self.anchor_roi.height >= self.grid_size * 24
            )
            else 1
        )

        self._target_tiles = self._build_tile_states(
            self._target_ref, self._target_effective_grid, self._target_kf, self._target_window
        )
        self._anchor_tiles = self._build_tile_states(
            self._anchor_ref, self._anchor_effective_grid, self._anchor_kf, self._anchor_window
        )

    def _build_tile_states(
        self,
        ref_gray: np.ndarray,
        effective_grid: int,
        root_kf: _KeyframeChannelState,
        root_window: np.ndarray,
    ) -> list[tuple[tuple[int, int, int, int], _KeyframeChannelState, np.ndarray]]:
        h, w = ref_gray.shape[:2]
        if effective_grid <= 1:
            if self.subpixel_method == "upsampled_zncc":
                _prepare_zncc_reference(root_kf, root_window)
            return [((0, h, 0, w), root_kf, root_window)]
        tiles: list[tuple[tuple[int, int, int, int], _KeyframeChannelState, np.ndarray]] = []
        for y0, y1, x0, x1 in _compute_subgrid_boxes(w, h, effective_grid):
            sub_ref = np.ascontiguousarray(ref_gray[y0:y1, x0:x1])
            sub_norm = _normalise_patch(sub_ref)
            win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
            kf_state = _KeyframeChannelState(sub_ref, sub_norm)
            if self.subpixel_method == "upsampled_zncc":
                _prepare_zncc_reference(kf_state, win)
            tiles.append(((y0, y1, x0, x1), kf_state, win))
        return tiles

    def _measure_roi(
        self,
        crop: np.ndarray,
        tiles: list[tuple[tuple[int, int, int, int], _KeyframeChannelState, np.ndarray]],
        effective_grid: int,
    ) -> tuple[float, float, float, float, bool]:
        """Measure displacement for an ROI (single patch or spatial median over sub-grid)."""
        if effective_grid <= 1:
            _, kf, win = tiles[0]
            norm_crop = _normalise_patch(crop)
            dx, dy, resp, promoted = self._measure_channel(kf, crop, norm_crop, win)
            return dx, dy, resp, (1.0 if resp >= self.min_response else 0.0), promoted

        dx_valid: list[float] = []
        dy_valid: list[float] = []
        resp_valid: list[float] = []
        any_promoted = False

        for (y0, y1, x0, x1), kf, win in tiles:
            sub_raw = np.ascontiguousarray(crop[y0:y1, x0:x1])
            if float(np.std(sub_raw)) < self.min_texture_std:
                continue
            sub_norm = _normalise_patch(sub_raw)
            dx_i, dy_i, resp_i, promoted = self._measure_channel(kf, sub_raw, sub_norm, win)
            if promoted:
                any_promoted = True
            if resp_i < self.min_response:
                continue
            dx_valid.append(dx_i)
            dy_valid.append(dy_i)
            resp_valid.append(resp_i)

        valid_ratio = float(len(dx_valid) / len(tiles)) if tiles else 0.0
        if valid_ratio < 0.4 or not dx_valid:
            mean_bad_resp = float(np.median(resp_valid)) if resp_valid else 0.0
            return float("nan"), float("nan"), mean_bad_resp, valid_ratio, any_promoted

        return (
            float(np.median(dx_valid)),
            float(np.median(dy_valid)),
            float(np.median(resp_valid)),
            valid_ratio,
            any_promoted,
        )

    def _measure_channel(
        self,
        channel: _KeyframeChannelState,
        raw_crop: np.ndarray,
        norm_crop: np.ndarray,
        window: np.ndarray,
    ) -> tuple[float, float, float, bool]:
        """Measure channel shift and optionally promote keyframe on a clean zero-crossing."""
        if self.subpixel_method == "phase_correlate":
            (raw_dx, raw_dy), raw_response = cv2.phaseCorrelate(
                channel.ref_norm, norm_crop, window
            )
            resp = float(np.clip(raw_response, 0.0, 1.0))
        else:
            raw_dx, raw_dy, resp = _estimate_upsampled_zncc(
                channel, norm_crop, window, self.upsample_factor
            )
        if not self.adaptive_keyframe:
            return float(raw_dx), float(raw_dy), resp, False

        total_dx = channel.offset_x + float(raw_dx)
        total_dy = channel.offset_y + float(raw_dy)
        channel.frames_since_keyframe += 1

        promoted = False
        if (
            channel.frames_since_keyframe >= self.keyframe_interval
            and resp >= 0.75
            and math.hypot(float(raw_dx), float(raw_dy)) <= 0.20
        ):
            # Promote on near-zero-crossing so illumination drift resets without random-walk accumulation
            channel.ref = np.ascontiguousarray(raw_crop)
            channel.ref_norm = norm_crop
            channel.offset_x += float(raw_dx)
            channel.offset_y += float(raw_dy)
            channel.frames_since_keyframe = 0
            if self.subpixel_method == "upsampled_zncc":
                _prepare_zncc_reference(channel, window)
            else:
                channel.ref_fft_conj = None
                channel.ref_win_energy = 0.0
            self.keyframe_updates += 1
            promoted = True

        return total_dx, total_dy, resp, promoted

    def recalibrate(self, target_patch: np.ndarray, anchor_patch: np.ndarray) -> None:
        """Replace target and anchor references with newly acquired patches."""
        target_gray = to_gray_float(target_patch)
        anchor_gray = to_gray_float(anchor_patch)
        expected_target_shape = (self.target_roi.height, self.target_roi.width)
        expected_anchor_shape = (self.anchor_roi.height, self.anchor_roi.width)
        if target_gray.shape != expected_target_shape:
            raise ValueError(
                f"Target patch shape {target_gray.shape} does not match expected {expected_target_shape}"
            )
        if anchor_gray.shape != expected_anchor_shape:
            raise ValueError(
                f"Anchor patch shape {anchor_gray.shape} does not match expected {expected_anchor_shape}"
            )
        if not np.all(np.isfinite(target_gray)):
            raise ValueError("Target patch contains non-finite values")
        if not np.all(np.isfinite(anchor_gray)):
            raise ValueError("Anchor patch contains non-finite values")

        target_std = float(np.std(target_gray))
        anchor_std = float(np.std(anchor_gray))
        if target_std < self.min_texture_std:
            raise ValueError(
                f"Target patch lacks visible texture (std={target_std:.2f} < {self.min_texture_std:.1f})"
            )
        if anchor_std < self.min_texture_std:
            raise ValueError(
                f"Anchor patch lacks visible texture (std={anchor_std:.2f} < {self.min_texture_std:.1f})"
            )

        new_target_ref = np.ascontiguousarray(target_gray)
        new_anchor_ref = np.ascontiguousarray(anchor_gray)
        new_target_ref_norm = _normalise_patch(new_target_ref)
        new_anchor_ref_norm = _normalise_patch(new_anchor_ref)

        self._target_ref = new_target_ref
        self._anchor_ref = new_anchor_ref
        self._target_ref_norm = new_target_ref_norm
        self._anchor_ref_norm = new_anchor_ref_norm
        self._init_channel_grids()

    def process_patches(
        self,
        target_patch: np.ndarray,
        anchor_patch: np.ndarray,
        timestamp_s: float,
    ) -> MotionSample:
        """Measure displacement using isolated target and anchor crops."""
        if not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")

        try:
            target_crop = to_gray_float(target_patch)
            anchor_crop = to_gray_float(anchor_patch)
        except Exception as exc:
            return MotionSample(
                timestamp_s=float(timestamp_s),
                target_dx_px=float("nan"),
                target_dy_px=float("nan"),
                anchor_dx_px=float("nan"),
                anchor_dy_px=float("nan"),
                relative_dx_px=float("nan"),
                relative_dy_px=float("nan"),
                target_response=0.0,
                anchor_response=0.0,
                valid=False,
                rejection_reason=f"invalid_patch_input: {exc}",
            )

        expected_target_shape = (self.target_roi.height, self.target_roi.width)
        expected_anchor_shape = (self.anchor_roi.height, self.anchor_roi.width)
        if (
            target_crop.shape != expected_target_shape
            or anchor_crop.shape != expected_anchor_shape
        ):
            return MotionSample(
                timestamp_s=float(timestamp_s),
                target_dx_px=float("nan"),
                target_dy_px=float("nan"),
                anchor_dx_px=float("nan"),
                anchor_dy_px=float("nan"),
                relative_dx_px=float("nan"),
                relative_dy_px=float("nan"),
                target_response=0.0,
                anchor_response=0.0,
                valid=False,
                rejection_reason="invalid_crop_dimensions",
            )

        target_finite = bool(np.all(np.isfinite(target_crop)))
        anchor_finite = bool(np.all(np.isfinite(anchor_crop)))
        if not (target_finite and anchor_finite):
            reasons = []
            if not target_finite:
                reasons.append("target_non_finite")
            if not anchor_finite:
                reasons.append("anchor_non_finite")
            return MotionSample(
                timestamp_s=float(timestamp_s),
                target_dx_px=float("nan"),
                target_dy_px=float("nan"),
                anchor_dx_px=float("nan"),
                anchor_dy_px=float("nan"),
                relative_dx_px=float("nan"),
                relative_dy_px=float("nan"),
                target_response=0.0,
                anchor_response=0.0,
                valid=False,
                rejection_reason="; ".join(reasons),
            )

        target_std = float(np.std(target_crop))
        anchor_std = float(np.std(anchor_crop))
        target_tex_ok = target_std >= self.min_texture_std
        anchor_tex_ok = anchor_std >= self.min_texture_std

        if not (target_tex_ok and anchor_tex_ok):
            reasons = []
            if not target_tex_ok:
                reasons.append(
                    f"target_low_texture (std={target_std:.2f} < {self.min_texture_std:.2f})"
                )
            if not anchor_tex_ok:
                reasons.append(
                    f"anchor_low_texture (std={anchor_std:.2f} < {self.min_texture_std:.2f})"
                )
            return MotionSample(
                timestamp_s=float(timestamp_s),
                target_dx_px=float("nan"),
                target_dy_px=float("nan"),
                anchor_dx_px=float("nan"),
                anchor_dy_px=float("nan"),
                relative_dx_px=float("nan"),
                relative_dy_px=float("nan"),
                target_response=0.0,
                anchor_response=0.0,
                valid=False,
                rejection_reason="; ".join(reasons),
            )

        target_dx, target_dy, target_resp, target_patch_ratio, target_promoted = (
            self._measure_roi(
                target_crop, self._target_tiles, self._target_effective_grid
            )
        )
        anchor_dx, anchor_dy, anchor_resp, anchor_patch_ratio, anchor_promoted = (
            self._measure_roi(
                anchor_crop, self._anchor_tiles, self._anchor_effective_grid
            )
        )
        if target_promoted and self._target_effective_grid <= 1:
            self._target_ref = self._target_kf.ref
            self._target_ref_norm = self._target_kf.ref_norm
        if anchor_promoted and self._anchor_effective_grid <= 1:
            self._anchor_ref = self._anchor_kf.ref
            self._anchor_ref_norm = self._anchor_kf.ref_norm

        frame_valid_patch_ratio = (
            float(min(target_patch_ratio, anchor_patch_ratio))
            if (self._target_effective_grid > 1 or self._anchor_effective_grid > 1)
            else 1.0
        )

        target_grid_ok = (
            target_patch_ratio >= 0.4
            if self._target_effective_grid > 1
            else (target_resp >= self.min_response)
        )
        anchor_grid_ok = (
            anchor_patch_ratio >= 0.4
            if self._anchor_effective_grid > 1
            else (anchor_resp >= self.min_response)
        )

        if not (target_grid_ok and anchor_grid_ok):
            reasons = []
            if not target_grid_ok:
                if self._target_effective_grid > 1:
                    reasons.append(
                        f"target_multipatch_insufficient (valid_patch_ratio={target_patch_ratio:.2f} < 0.40)"
                    )
                else:
                    reasons.append(
                        f"target_low_response (response={target_resp:.3f} < {self.min_response:.3f})"
                    )
            if not anchor_grid_ok:
                if self._anchor_effective_grid > 1:
                    reasons.append(
                        f"anchor_multipatch_insufficient (valid_patch_ratio={anchor_patch_ratio:.2f} < 0.40)"
                    )
                else:
                    reasons.append(
                        f"anchor_low_response (response={anchor_resp:.3f} < {self.min_response:.3f})"
                    )
            return MotionSample(
                timestamp_s=float(timestamp_s),
                target_dx_px=float("nan"),
                target_dy_px=float("nan"),
                anchor_dx_px=float("nan"),
                anchor_dy_px=float("nan"),
                relative_dx_px=float("nan"),
                relative_dy_px=float("nan"),
                target_response=target_resp,
                anchor_response=anchor_resp,
                valid=False,
                rejection_reason="; ".join(reasons),
                valid_patch_ratio=frame_valid_patch_ratio,
            )

        return MotionSample(
            timestamp_s=float(timestamp_s),
            target_dx_px=float(target_dx),
            target_dy_px=float(target_dy),
            anchor_dx_px=float(anchor_dx),
            anchor_dy_px=float(anchor_dy),
            relative_dx_px=float(target_dx - anchor_dx),
            relative_dy_px=float(target_dy - anchor_dy),
            target_response=target_resp,
            anchor_response=anchor_resp,
            valid=True,
            rejection_reason=None,
            valid_patch_ratio=frame_valid_patch_ratio,
        )

    def process(self, frame: np.ndarray, timestamp_s: float) -> MotionSample:
        gray = to_gray_float(frame)
        if self._frame_shape is not None and gray.shape != self._frame_shape:
            raise ValueError(
                f"Frame size changed from {self._frame_shape[::-1]} to {gray.shape[::-1]}"
            )
        if not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")

        target_crop = self.target_roi.crop(gray)
        anchor_crop = self.anchor_roi.crop(gray)
        return self.process_patches(target_crop, anchor_crop, timestamp_s)



def _normalise_patch(patch: np.ndarray) -> np.ndarray:
    """Remove per-patch DC level and normalize contrast before registration."""
    result = np.asarray(patch, dtype=np.float32).copy()
    result -= float(np.mean(result))
    standard_deviation = float(np.std(result))
    if standard_deviation > 1e-6:
        result /= standard_deviation
    return np.ascontiguousarray(result)


def to_gray_float(frame: np.ndarray) -> np.ndarray:
    if frame is None or not isinstance(frame, np.ndarray):
        raise ValueError("frame must be a non-empty NumPy array")
    if frame.size == 0:
        raise ValueError("frame is empty")
    if frame.ndim == 3:
        if frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("frame must have 1, 3 or 4 channels")
    elif frame.ndim != 2:
        raise ValueError("frame must be a 2D grayscale or 3D color image")
    return np.ascontiguousarray(frame.astype(np.float32, copy=False))


def _rectangles_overlap(a: ROI, b: ROI) -> bool:
    return not (
        a.x + a.width <= b.x
        or b.x + b.width <= a.x
        or a.y + a.height <= b.y
        or b.y + b.height <= a.y
    )


def check_roi_texture(frame: np.ndarray, roi: ROI, min_std: float = 2.0) -> tuple[bool, float]:
    """Check if an ROI in a frame has sufficient texture/contrast.

    Returns (has_texture, standard_deviation). Flat or near-monochrome regions
    fail this check because phase correlation requires spatial intensity variations.
    """
    gray = to_gray_float(frame)
    roi.validate(gray.shape, name="roi")
    patch = roi.crop(gray)
    std_dev = float(np.std(patch))
    return (std_dev >= min_std, std_dev)


def validate_rois(
    frame: np.ndarray,
    target_roi: ROI,
    anchor_roi: ROI,
    *,
    min_size: int = 32,
    min_texture_std: float = 2.0,
) -> list[str]:
    """Validate target and anchor ROIs against frame bounds, size, overlap, and texture.

    Returns a list of error messages. An empty list indicates valid ROIs.
    """
    errors: list[str] = []
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return ["Frame is empty or invalid"]

    gray = to_gray_float(frame)
    h, w = gray.shape[:2]

    # Target ROI bounds & size
    if target_roi.width < min_size or target_roi.height < min_size:
        errors.append(
            f"Target ROI must be at least {min_size}x{min_size} pixels (got {target_roi.width}x{target_roi.height})"
        )
    if (
        target_roi.x < 0
        or target_roi.y < 0
        or target_roi.x + target_roi.width > w
        or target_roi.y + target_roi.height > h
    ):
        errors.append(f"Target ROI lies outside frame dimensions ({w}x{h})")

    # Anchor ROI bounds & size
    if anchor_roi.width < min_size or anchor_roi.height < min_size:
        errors.append(
            f"Anchor ROI must be at least {min_size}x{min_size} pixels (got {anchor_roi.width}x{anchor_roi.height})"
        )
    if (
        anchor_roi.x < 0
        or anchor_roi.y < 0
        or anchor_roi.x + anchor_roi.width > w
        or anchor_roi.y + anchor_roi.height > h
    ):
        errors.append(f"Anchor ROI lies outside frame dimensions ({w}x{h})")

    # Overlap check
    if not errors and _rectangles_overlap(target_roi, anchor_roi):
        errors.append("Target ROI and Anchor ROI must not overlap")

    # Texture checks (only if ROIs are within frame bounds)
    if not errors:
        target_patch = target_roi.crop(gray)
        target_std = float(np.std(target_patch))
        if target_std < min_texture_std:
            errors.append(
                f"Target ROI lacks visible texture/contrast (std={target_std:.2f} < {min_texture_std:.1f}); "
                "select a region with visible edges or texture"
            )

        anchor_patch = anchor_roi.crop(gray)
        anchor_std = float(np.std(anchor_patch))
        if anchor_std < min_texture_std:
            errors.append(
                f"Anchor ROI lacks visible texture/contrast (std={anchor_std:.2f} < {min_texture_std:.1f}); "
                "select a static region with visible edges or texture"
            )

    return errors


def draw_rois_on_frame(
    frame: np.ndarray,
    target_roi: ROI | None = None,
    anchor_roi: ROI | None = None,
) -> np.ndarray:
    """Draw target (green) and anchor (orange) bounding boxes on a frame."""
    out = frame.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    if target_roi is not None:
        cv2.rectangle(
            out,
            (target_roi.x, target_roi.y),
            (target_roi.x + target_roi.width, target_roi.y + target_roi.height),
            (0, 255, 0),
            2,
        )
        cv2.putText(
            out,
            f"Target ({target_roi.width}x{target_roi.height})",
            (target_roi.x, max(18, target_roi.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    if anchor_roi is not None:
        cv2.rectangle(
            out,
            (anchor_roi.x, anchor_roi.y),
            (anchor_roi.x + anchor_roi.width, anchor_roi.y + anchor_roi.height),
            (0, 140, 255),
            2,
        )
        cv2.putText(
            out,
            f"Anchor ({anchor_roi.width}x{anchor_roi.height})",
            (anchor_roi.x, max(18, anchor_roi.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )

    return out
