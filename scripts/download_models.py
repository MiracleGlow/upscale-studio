"""CLI utility to pre-download ONNX upscaling and face restoration models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models_registry import (  # noqa: E402
    ALL_MODEL_KEYS,
    DEFAULT_MODEL_KEYS,
    MODELS,
    ensure_model_downloaded,
    is_model_downloaded,
)


def _download_one(key: str) -> None:
    spec = MODELS[key]
    if is_model_downloaded(key):
        print(f"[OK] {key} ({spec.filename}) sudah tersedia.")
        return

    print(f"[DL] Mengunduh {key} ({spec.filename}, ~{spec.expected_size_mb:.2f} MB)...")

    def _progress(pct: int, done_mb: float, total_mb: float) -> None:
        if pct % 10 == 0 or pct == 100:
            print(f"     {key}: {pct}% ({done_mb:.1f}/{total_mb:.1f} MB)", end="\r", flush=True)

    path = ensure_model_downloaded(key, progress_cb=_progress)
    print(f"\n[OK] Tersimpan di {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ONNX models for Image Upscaler")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--default", action="store_true", help="Download default fast models (turbo_4x, turbo_2x, face_detector)")
    group.add_argument("--all", action="store_true", help="Download all models including photo_4x, anime_4x, and GFPGANv1.4")
    group.add_argument("--model", choices=list(MODELS.keys()), help="Download a specific model key")
    args = parser.parse_args()

    keys = DEFAULT_MODEL_KEYS if args.default else (ALL_MODEL_KEYS if args.all else (args.model,))
    for key in keys:
        _download_one(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
