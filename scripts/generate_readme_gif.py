#!/usr/bin/env python3
"""Generate compact looping README demo GIF from verified PhaseSight UI audit screenshots."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO_ROOT / "reports" / "e2e_screenshots" / "ui_audit"
OUT_GIF = AUDIT_DIR / "phasesight_demo.gif"

TARGET_WIDTH = 960
BANNER_HEIGHT = 44
MAX_BYTES = 2_500_000

SCENES: tuple[tuple[str, str, str], ...] = (
    (
        "01_inspect_dark_vibefield.png",
        "1. Multi-Point Calibrated VibeField (2D Plate · Iso-Contours & Nodal Line)",
        "#38BDF8",
    ),
    (
        "01b_inspect_real_rotor.png",
        "2. Contactless 1D Shaft Mode Shape (500 FPS Steel Rotor)",
        "#10B981",
    ),
    (
        "04_runup_campbell_dark.png",
        "3. Transient Run-Up Campbell Spectrogram & Resonance Tracking",
        "#F59E0B",
    ),
    (
        "06_disturbance_lab_rejected.png",
        "4. Disturbance Lab -> Hard AI Interlock (Refuses Untrusted Footage)",
        "#EF4444",
    ),
)


def _load_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: Sequence[str] = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for path_str in candidates:
        p = Path(path_str)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _compose_slide(
    img_path: Path,
    caption: str,
    accent_hex: str,
    step_idx: int,
    total_steps: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing required UI audit screenshot: {img_path}")
    with Image.open(img_path) as raw:
        rgb = raw.convert("RGB")
        src_w, src_h = rgb.size
        scaled_h = int(round(src_h * (TARGET_WIDTH / float(src_w))))
        resized = rgb.resize((TARGET_WIDTH, scaled_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (TARGET_WIDTH, scaled_h + BANNER_HEIGHT), (11, 14, 20))
    canvas.paste(resized, (0, BANNER_HEIGHT))

    draw = ImageDraw.Draw(canvas)
    # Crisp dark chrome header & step accent rule
    draw.rectangle([(0, 0), (TARGET_WIDTH, BANNER_HEIGHT - 1)], fill=(15, 19, 27))
    draw.line([(0, BANNER_HEIGHT - 2), (TARGET_WIDTH, BANNER_HEIGHT - 2)], fill=(38, 46, 61), width=1)
    prog_w = int(round(TARGET_WIDTH * ((step_idx + 1) / float(total_steps))))
    draw.line([(0, BANNER_HEIGHT - 2), (prog_w, BANNER_HEIGHT - 2)], fill=accent_hex, width=2)

    # Small semantic indicator square
    draw.rectangle([(16, 15), (26, 25)], fill=accent_hex)
    draw.text((36, 11), caption, fill=(243, 244, 246), font=font)
    return canvas


def build_demo_gif(out_path: Path = OUT_GIF) -> Path:
    font = _load_font(size=18)
    slides: list[Image.Image] = []
    for idx, (fname, caption, accent) in enumerate(SCENES):
        slides.append(_compose_slide(AUDIT_DIR / fname, caption, accent, idx, len(SCENES), font))

    # Build clean cross-slide frames while keeping output crisp and strictly <= 2.5 MB
    quantized_frames: list[Image.Image] = []
    durations: list[int] = []
    for i, slide in enumerate(slides):
        q_main = slide.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        quantized_frames.append(q_main)
        durations.append(2800)

        nxt = slides[(i + 1) % len(slides)]
        blend = Image.blend(slide, nxt, alpha=0.5)
        q_blend = blend.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        quantized_frames.append(q_blend)
        durations.append(120)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantized_frames[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=quantized_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )

    size_bytes = out_path.stat().st_size
    if size_bytes > MAX_BYTES:
        # Fallback without intermediate blend frames so file size stays strictly <= 2.5 MB
        slides_only = [
            s.quantize(colors=224, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
            for s in slides
        ]
        slides_only[0].save(
            out_path,
            format="GIF",
            save_all=True,
            append_images=slides_only[1:],
            duration=[2800] * len(slides_only),
            loop=0,
            optimize=True,
            disposal=2,
        )
        size_bytes = out_path.stat().st_size

    assert size_bytes <= MAX_BYTES, f"GIF exceeded {MAX_BYTES} bytes: {size_bytes}"
    print(f"Wrote {out_path} ({size_bytes / (1024 * 1024):.2f} MB, {len(quantized_frames)} frames)")
    return out_path


if __name__ == "__main__":
    build_demo_gif()
