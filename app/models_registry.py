"""ONNX model specifications, UI mode mappings, and thread-safe downloader."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import httpx

from app.config import settings


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    native_scale: int
    expected_size_mb: float
    urls: tuple[str, ...]
    description: str


MODELS: Dict[str, ModelSpec] = {
    "turbo_4x": ModelSpec(
        key="turbo_4x",
        filename="4xNomos8k_span_otf_weak_fp32_opset17.onnx",
        native_scale=4,
        expected_size_mb=1.64,
        urls=(
            "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xNomos8k_span_otf_weak_fp32_opset17.onnx",
            "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4x-ClearRealityV1-fp32-opset17.onnx",
        ),
        description="SPAN 4x OTF cepat untuk foto web & restorasi ringan",
    ),
    "turbo_2x": ModelSpec(
        key="turbo_2x",
        filename="2xNomosUni_compact_otf_medium.onnx",
        native_scale=2,
        expected_size_mb=2.30,
        urls=(
            "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/2xNomosUni_compact_otf_medium.onnx",
            "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/2x-spanx2-ch48.onnx",
        ),
        description="Compact 2x OTF cepat untuk perbesaran 2x langsung",
    ),
    "photo_4x": ModelSpec(
        key="photo_4x",
        filename="4x-UltraSharpV2_Lite_fp32_op17.onnx",
        native_scale=4,
        expected_size_mb=28.53,
        urls=(
            "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_Lite_fp32_op17.onnx",
            "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/realesr-general-x4v3.onnx",
        ),
        description="UltraSharp V2 Lite (RealPLKSR) untuk tekstur foto tajam",
    ),
    "anime_4x": ModelSpec(
        key="anime_4x",
        filename="RealESRGAN_x4plus_anime_6B.onnx",
        native_scale=4,
        expected_size_mb=17.08,
        urls=(
            "https://huggingface.co/deepghs/imgutils-models/resolve/main/real_esrgan/RealESRGAN_x4plus_anime_6B.onnx",
            "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/upscayl-digital-art-4x.onnx",
        ),
        description="Real-ESRGAN Anime 6B untuk ilustrasi, komik, dan 2D art",
    ),
    "face_detector": ModelSpec(
        key="face_detector",
        filename="face_detection_yunet_2023mar.onnx",
        native_scale=1,
        expected_size_mb=0.23,
        urls=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ),
        description="OpenCV YuNet face detector",
    ),
    "face_enhance": ModelSpec(
        key="face_enhance",
        filename="GFPGANv1.4.onnx",
        native_scale=1,
        expected_size_mb=324.49,
        urls=(
            "https://huggingface.co/Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx",
            "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.onnx",
        ),
        description="GFPGAN v1.4 untuk restorasi detail wajah",
    ),
}


UI_MODES: List[dict] = [
    {
        "id": "turbo",
        "name": "Cepat / Turbo",
        "subtitle": "SPAN OTF • Sangat cepat di CPU, cocok untuk foto umum & batch",
        "badge_speed": "Tercepat",
        "badge_quality": "Natural",
        "models_by_scale": {"2": "turbo_2x", "4": "turbo_4x"},
    },
    {
        "id": "photo",
        "name": "Foto Detail (Ultra)",
        "subtitle": "UltraSharp V2 Lite • Tekstur mikro & ketajaman tinggi",
        "badge_speed": "Seimbang",
        "badge_quality": "Ultra Tajam",
        "models_by_scale": {"2": "photo_4x", "4": "photo_4x"},
    },
    {
        "id": "anime",
        "name": "Anime / Ilustrasi",
        "subtitle": "Real-ESRGAN 6B • Garis bersih & warna rata tanpa noise",
        "badge_speed": "Sedang",
        "badge_quality": "Ilustrasi 2D",
        "models_by_scale": {"2": "anime_4x", "4": "anime_4x"},
    },
]


DEFAULT_MODEL_KEYS = ("turbo_4x", "turbo_2x", "face_detector")
ALL_MODEL_KEYS = tuple(MODELS.keys())

_DOWNLOAD_LOCKS: Dict[str, threading.Lock] = {k: threading.Lock() for k in MODELS}


def get_model_path(key: str) -> Path:
    if key not in MODELS:
        raise KeyError(f"Unknown model key: {key}")
    return settings.models_dir / MODELS[key].filename


def is_model_downloaded(key: str) -> bool:
    path = get_model_path(key)
    return path.is_file() and path.stat().st_size > 100 * 1024


def resolve_upscale_model_key(mode: str, scale: int) -> str:
    for entry in UI_MODES:
        if entry["id"] == mode:
            return entry["models_by_scale"][str(scale)]
    raise ValueError(f"Mode AI tidak dikenal: {mode}")


def get_modes_status() -> dict:
    modes_out = []
    for entry in UI_MODES:
        m4_key = entry["models_by_scale"]["4"]
        m2_key = entry["models_by_scale"]["2"]
        m4_spec = MODELS[m4_key]
        m2_spec = MODELS[m2_key]
        modes_out.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "subtitle": entry["subtitle"],
                "badge_speed": entry["badge_speed"],
                "badge_quality": entry["badge_quality"],
                "ready_4x": is_model_downloaded(m4_key),
                "ready_2x": is_model_downloaded(m2_key),
                "size_4x_mb": m4_spec.expected_size_mb,
                "size_2x_mb": m2_spec.expected_size_mb,
            }
        )

    return {
        "modes": modes_out,
        "face_enhance": {
            "ready": is_model_downloaded("face_detector")
            and is_model_downloaded("face_enhance"),
            "size_mb": round(
                MODELS["face_detector"].expected_size_mb
                + MODELS["face_enhance"].expected_size_mb,
                1,
            ),
        },
    }


def ensure_model_downloaded(
    key: str,
    progress_cb: Optional[Callable[[int, float, float], None]] = None,
) -> Path:
    """Ensure the ONNX model file exists locally, downloading with fallback URLs if needed."""
    spec = MODELS[key]
    dest = get_model_path(key)
    if is_model_downloaded(key):
        return dest

    lock = _DOWNLOAD_LOCKS[key]
    with lock:
        if is_model_downloaded(key):
            return dest

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".onnx.part")
        last_err: Optional[Exception] = None

        for url in spec.urls:
            try:
                if part.exists():
                    part.unlink()
                timeout = httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=20.0)
                with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                    with client.stream("GET", url, headers={"User-Agent": "ImageUpscaler/1.0"}) as resp:
                        resp.raise_for_status()
                        total_bytes = int(resp.headers.get("content-length") or 0)
                        downloaded = 0
                        last_pct = -1
                        with part.open("wb") as f:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                if not chunk:
                                    continue
                                f.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb and total_bytes > 0:
                                    pct = min(100, int(downloaded * 100 / total_bytes))
                                    if pct != last_pct:
                                        last_pct = pct
                                        progress_cb(
                                            pct,
                                            downloaded / (1024 * 1024),
                                            total_bytes / (1024 * 1024),
                                        )

                if not part.exists() or part.stat().st_size <= 100 * 1024:
                    raise RuntimeError(f"Downloaded file too small from {url}")

                part.replace(dest)
                return dest
            except Exception as exc:
                last_err = exc
                if part.exists():
                    try:
                        part.unlink()
                    except OSError:
                        pass

        raise RuntimeError(f"Gagal mengunduh model '{key}': {last_err}")
