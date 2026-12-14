"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name, "").strip()
    return raw if raw else default


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p.resolve()


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    models_dir: Path
    storage_dir: Path
    device: str
    threads: int
    tile_size: int
    tile_overlap: int
    max_loaded_models: int
    max_concurrent_jobs: int
    max_file_mb: int
    max_input_px: int
    max_output_mp: int
    max_batch: int
    job_ttl_seconds: int


def load_settings() -> Settings:
    cpu_count = os.cpu_count() or 4
    default_threads = max(1, min(cpu_count, 8))

    models_dir = _resolve_path(_env_str("UPSCALE_MODELS_DIR", "./models"))
    storage_dir = _resolve_path(_env_str("UPSCALE_STORAGE_DIR", "./storage"))
    models_dir.mkdir(parents=True, exist_ok=True)
    storage_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        host=_env_str("HOST", "0.0.0.0"),
        port=_env_int("PORT", 8000),
        models_dir=models_dir,
        storage_dir=storage_dir,
        device=_env_str("UPSCALE_DEVICE", "auto").lower(),
        threads=max(1, _env_int("UPSCALE_THREADS", default_threads)),
        tile_size=max(64, _env_int("UPSCALE_TILE_SIZE", 256)),
        tile_overlap=max(8, _env_int("UPSCALE_TILE_OVERLAP", 24)),
        max_loaded_models=max(1, _env_int("UPSCALE_MAX_LOADED_MODELS", 2)),
        max_concurrent_jobs=max(1, _env_int("UPSCALE_MAX_CONCURRENT_JOBS", 1)),
        max_file_mb=max(1, _env_int("UPSCALE_MAX_FILE_MB", 20)),
        max_input_px=max(256, _env_int("UPSCALE_MAX_INPUT_PX", 2048)),
        max_output_mp=max(1, _env_int("UPSCALE_MAX_OUTPUT_MP", 40)),
        max_batch=max(1, _env_int("UPSCALE_MAX_BATCH", 10)),
        job_ttl_seconds=max(60, _env_int("UPSCALE_JOB_TTL_SECONDS", 1800)),
    )


settings = load_settings()
