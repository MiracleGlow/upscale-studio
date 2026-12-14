"""End-to-end image upscaling pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageOps

from app.config import settings
from app.engine.face_enhance import enhance_faces
from app.engine.session_cache import session_cache
from app.engine.tiling import JobCancelledError, run_tiled_upscale
from app.models_registry import (
    MODELS,
    ensure_model_downloaded,
    resolve_upscale_model_key,
)


@dataclass
class UpscaleResult:
    orig_width: int
    orig_height: int
    out_width: int
    out_height: int
    out_size_bytes: int
    faces_enhanced: int
    elapsed_sec: float
    model_used: str
    had_alpha: bool


ProgressCallback = Callable[[str, int, str], None]


def _save_output_image(
    pil_img: Image.Image,
    dest_path: Path,
    output_format: str,
    quality: int,
    strip_metadata: bool,
) -> None:
    fmt = output_format.lower()
    quality = max(60, min(100, int(quality)))

    if fmt in ("jpg", "jpeg"):
        if pil_img.mode == "RGBA":
            bg = Image.new("RGB", pil_img.size, (255, 255, 255))
            bg.paste(pil_img, mask=pil_img.split()[3])
            rgb_img = bg
        else:
            rgb_img = pil_img.convert("RGB")
        save_kwargs = {"format": "JPEG", "quality": quality, "optimize": True}
        if quality >= 90:
            save_kwargs["subsampling"] = 0
        rgb_img.save(dest_path, **save_kwargs)
    elif fmt == "webp":
        save_img = pil_img if pil_img.mode in ("RGB", "RGBA") else pil_img.convert("RGB")
        save_img.save(
            dest_path,
            format="WEBP",
            quality=quality,
            lossless=(quality >= 100),
            method=4,
        )
    else:
        save_img = pil_img if pil_img.mode in ("RGB", "RGBA") else pil_img.convert("RGB")
        save_img.save(dest_path, format="PNG", optimize=True, compress_level=6)


def process_image(
    input_path: Path,
    orig_preview_path: Path,
    output_path: Path,
    scale: int = 4,
    mode: str = "turbo",
    face_enhance: bool = False,
    face_weight: float = 0.75,
    output_format: str = "png",
    quality: int = 92,
    strip_metadata: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> UpscaleResult:
    """Run full upscale pipeline on one image file."""
    t0 = time.perf_counter()

    def _emit(stage: str, pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, max(0, min(100, int(pct))), msg)

    if scale not in (2, 4):
        raise ValueError("Skala perbesaran harus 2x atau 4x.")

    _emit("preparing", 2, "Membaca gambar...")
    with Image.open(input_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        orig_w, orig_h = img.size

        if max(orig_w, orig_h) > settings.max_input_px:
            raise ValueError(
                f"Resolusi input ({orig_w}×{orig_h}) melebihi batas maksimum {settings.max_input_px}px per sisi."
            )

        target_w = orig_w * scale
        target_h = orig_h * scale
        out_mp = (target_w * target_h) / 1_000_000.0
        if out_mp > settings.max_output_mp:
            raise ValueError(
                f"Resolusi output ({target_w}×{target_h}, {out_mp:.1f} MP) melebihi batas {settings.max_output_mp} MP."
            )

        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            alpha_channel = rgba.split()[3]
            rgb_img = rgba.convert("RGB")
            rgba.save(orig_preview_path, format="PNG")
        else:
            alpha_channel = None
            rgb_img = img.convert("RGB")
            rgb_img.save(orig_preview_path, format="PNG")

    if cancel_check and cancel_check():
        raise JobCancelledError("Dibatalkan oleh pengguna.")

    model_key = resolve_upscale_model_key(mode, scale)
    model_spec = MODELS[model_key]

    def _dl_upscaler_cb(pct: int, done_mb: float, total_mb: float) -> None:
        _emit(
            "downloading",
            int(2 + pct * 0.13),
            f"Mengunduh model AI ({done_mb:.1f}/{total_mb:.1f} MB)...",
        )

    _emit("loading_model", 10, f"Menyiapkan model {model_spec.filename}...")
    model_path = ensure_model_downloaded(model_key, progress_cb=_dl_upscaler_cb)
    sess_info = session_cache.get(model_path)

    img_np = np.asarray(rgb_img, dtype=np.uint8)

    # Progress budget: upscaling takes 15% -> 85% (or 15% -> 72% if face enhance enabled)
    upscale_end_pct = 72 if face_enhance else 92

    def _tile_cb(done_tiles: int, total_tiles: int) -> None:
        ratio = done_tiles / max(1, total_tiles)
        pct = 15 + int(ratio * (upscale_end_pct - 15))
        _emit(
            "upscaling",
            pct,
            f"Memproses AI upscale (tile {done_tiles}/{total_tiles})...",
        )

    upscaled_np = run_tiled_upscale(
        session_info=sess_info,
        img_rgb_uint8=img_np,
        native_scale=model_spec.native_scale,
        tile_size=settings.tile_size,
        overlap=settings.tile_overlap,
        progress_cb=_tile_cb,
        cancel_check=cancel_check,
    )

    if model_spec.native_scale != scale:
        _emit("resizing", upscale_end_pct + 2, f"Menyesuaikan skala ke {scale}x...")
        tmp_pil = Image.fromarray(upscaled_np, mode="RGB")
        tmp_pil = tmp_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        upscaled_np = np.asarray(tmp_pil, dtype=np.uint8)

    faces_enhanced = 0
    if face_enhance:
        if cancel_check and cancel_check():
            raise JobCancelledError("Dibatalkan oleh pengguna.")

        def _dl_face_cb(pct: int, done_mb: float, total_mb: float) -> None:
            _emit(
                "downloading_face",
                72 + int(pct * 0.10),
                f"Mengunduh model wajah ({done_mb:.1f}/{total_mb:.1f} MB)...",
            )

        _emit("face_enhance", 74, "Mendeteksi & memperjelas wajah...")
        det_path = ensure_model_downloaded("face_detector")
        gfpgan_path = ensure_model_downloaded("face_enhance", progress_cb=_dl_face_cb)
        gfpgan_sess = session_cache.get(gfpgan_path)

        def _face_cb(done_f: int, total_f: int) -> None:
            pct = 82 + int((done_f / max(1, total_f)) * 12)
            _emit("face_enhance", pct, f"Memperjelas wajah ({done_f}/{total_f})...")

        upscaled_np, faces_enhanced = enhance_faces(
            img_rgb_uint8=upscaled_np,
            detector_path=det_path,
            gfpgan_session=gfpgan_sess,
            weight=face_weight,
            progress_cb=_face_cb,
            cancel_check=cancel_check,
        )

    _emit("encoding", 95, f"Menyimpan hasil ({output_format.upper()})...")
    out_pil = Image.fromarray(upscaled_np, mode="RGB")
    if alpha_channel is not None:
        up_alpha = alpha_channel.resize((target_w, target_h), Image.Resampling.LANCZOS)
        out_pil.putalpha(up_alpha)

    _save_output_image(
        pil_img=out_pil,
        dest_path=output_path,
        output_format=output_format,
        quality=quality,
        strip_metadata=strip_metadata,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    out_size = output_path.stat().st_size if output_path.exists() else 0
    _emit("done", 100, "Selesai!")

    return UpscaleResult(
        orig_width=orig_w,
        orig_height=orig_h,
        out_width=target_w,
        out_height=target_h,
        out_size_bytes=out_size,
        faces_enhanced=faces_enhanced,
        elapsed_sec=elapsed,
        model_used=model_spec.filename,
        had_alpha=has_alpha,
    )
