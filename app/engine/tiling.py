"""Tiled ONNX super-resolution inference with feathered overlap blending."""

from __future__ import annotations

import math
from typing import Callable, Optional

import cv2
import numpy as np

from app.engine.session_cache import SessionInfo


class JobCancelledError(Exception):
    """Raised when a running upscaling job is cancelled by the user."""


def _compute_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(32, tile_size - overlap)
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def _make_feather_mask(
    out_h: int,
    out_w: int,
    overlap_out: int,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> np.ndarray:
    """Create 2D linear feather mask; outer image boundaries stay weight 1.0."""
    wy = np.ones(out_h, dtype=np.float32)
    wx = np.ones(out_w, dtype=np.float32)

    ramp_len = max(1, min(overlap_out, out_h // 2))
    if has_top and ramp_len > 0:
        wy[:ramp_len] = np.linspace(0.0, 1.0, ramp_len, endpoint=False, dtype=np.float32) + (0.5 / ramp_len)
    if has_bottom and ramp_len > 0:
        wy[-ramp_len:] = np.linspace(1.0, 0.0, ramp_len, endpoint=False, dtype=np.float32)

    ramp_len_x = max(1, min(overlap_out, out_w // 2))
    if has_left and ramp_len_x > 0:
        wx[:ramp_len_x] = np.linspace(0.0, 1.0, ramp_len_x, endpoint=False, dtype=np.float32) + (0.5 / ramp_len_x)
    if has_right and ramp_len_x > 0:
        wx[-ramp_len_x:] = np.linspace(1.0, 0.0, ramp_len_x, endpoint=False, dtype=np.float32)

    mask = np.outer(wy, wx)[:, :, None]
    return mask


def _run_tile(session_info: SessionInfo, tile_rgb: np.ndarray, native_scale: int) -> np.ndarray:
    h, w, _ = tile_rgb.shape
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    if h + pad_h < 32:
        pad_h = 32 - h
    if w + pad_w < 32:
        pad_w = 32 - w

    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(tile_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = tile_rgb

    inp = padded.astype(np.float32) / 255.0
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    if session_info.input_dtype == np.float16:
        inp = inp.astype(np.float16)

    out = session_info.session.run(None, {session_info.input_name: inp})[0]
    out = np.squeeze(out, axis=0)
    out = np.transpose(out, (1, 2, 0)).astype(np.float32)

    # Crop out reflection padding in upscaled space
    out = out[: h * native_scale, : w * native_scale, :]

    # Standard ONNX super-resolution models output [0, 1]; handle [0, 255] defensively
    if float(np.max(out)) > 2.0:
        out_255 = out
    else:
        out_255 = out * 255.0

    return np.clip(out_255, 0.0, 255.0)


def run_tiled_upscale(
    session_info: SessionInfo,
    img_rgb_uint8: np.ndarray,
    native_scale: int,
    tile_size: int = 256,
    overlap: int = 24,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """Upscale an RGB uint8 image using overlapping tiles and feathered blending."""
    h, w, _ = img_rgb_uint8.shape
    out_h = h * native_scale
    out_w = w * native_scale

    if h <= tile_size and w <= tile_size:
        if cancel_check and cancel_check():
            raise JobCancelledError("Dibatalkan oleh pengguna.")
        if progress_cb:
            progress_cb(0, 1)
        out = _run_tile(session_info, img_rgb_uint8, native_scale)
        if progress_cb:
            progress_cb(1, 1)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    y_starts = _compute_starts(h, tile_size, overlap)
    x_starts = _compute_starts(w, tile_size, overlap)
    total_tiles = len(y_starts) * len(x_starts)

    output_acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)
    overlap_out = overlap * native_scale

    tile_idx = 0
    for yi, y0 in enumerate(y_starts):
        y1 = min(h, y0 + tile_size)
        for xi, x0 in enumerate(x_starts):
            if cancel_check and cancel_check():
                raise JobCancelledError("Dibatalkan oleh pengguna.")

            x1 = min(w, x0 + tile_size)
            tile_rgb = img_rgb_uint8[y0:y1, x0:x1, :]
            tile_out = _run_tile(session_info, tile_rgb, native_scale)

            oy0, oy1 = y0 * native_scale, y1 * native_scale
            ox0, ox1 = x0 * native_scale, x1 * native_scale

            mask = _make_feather_mask(
                out_h=oy1 - oy0,
                out_w=ox1 - ox0,
                overlap_out=overlap_out,
                has_top=(yi > 0),
                has_bottom=(yi < len(y_starts) - 1),
                has_left=(xi > 0),
                has_right=(xi < len(x_starts) - 1),
            )

            output_acc[oy0:oy1, ox0:ox1, :] += tile_out * mask
            weight_acc[oy0:oy1, ox0:ox1, :] += mask

            tile_idx += 1
            if progress_cb:
                progress_cb(tile_idx, total_tiles)

    blended = output_acc / np.maximum(weight_acc, 1e-6)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)
