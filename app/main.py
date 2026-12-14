"""FastAPI application entrypoint for AI Image Upscaler Studio."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.config import BASE_DIR, settings
from app.engine.session_cache import select_providers, session_cache
from app.jobs import JobItem, JobSettings, job_manager
from app.models_registry import get_modes_status

STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    job_manager.start()
    try:
        yield
    finally:
        await job_manager.stop()


app = FastAPI(title="AI Image Upscaler Studio", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _safe_filename(raw: str, fallback: str = "image") -> str:
    name = Path(raw or fallback).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or fallback


def _media_type_for_format(fmt: str) -> str:
    f = fmt.lower()
    if f in ("jpg", "jpeg"):
        return "image/jpeg"
    if f == "webp":
        return "image/webp"
    return "image/png"


@app.get("/", response_class=HTMLResponse)
async def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend tidak ditemukan.")
    return FileResponse(index_file, media_type="text/html")


@app.get("/api/health")
async def api_health():
    active, queued = job_manager.active_counts()
    return {
        "status": "ok",
        "device": session_cache.active_device_label(),
        "providers": select_providers(settings.device),
        "threads": settings.threads,
        "tile_size": settings.tile_size,
        "active_jobs": active,
        "queued_jobs": queued,
        "limits": {
            "max_file_mb": settings.max_file_mb,
            "max_input_px": settings.max_input_px,
            "max_output_mp": settings.max_output_mp,
            "max_batch": settings.max_batch,
        },
    }


@app.get("/api/models")
async def api_models():
    return get_modes_status()


@app.post("/api/jobs", status_code=201)
async def create_job(
    files: List[UploadFile] = File(...),
    scale: int = Form(4),
    mode: str = Form("turbo"),
    face_enhance: bool = Form(False),
    face_weight: float = Form(0.75),
    output_format: str = Form("png"),
    quality: int = Form(92),
    strip_metadata: bool = Form(True),
):
    if not files:
        raise HTTPException(status_code=400, detail="Pilih minimal 1 gambar.")
    if len(files) > settings.max_batch:
        raise HTTPException(
            status_code=400,
            detail=f"Maksimal {settings.max_batch} gambar per batch.",
        )
    if scale not in (2, 4):
        raise HTTPException(status_code=400, detail="Skala harus 2x atau 4x.")
    if mode not in ("turbo", "photo", "anime"):
        raise HTTPException(status_code=400, detail="Mode AI tidak valid.")

    fmt = output_format.lower().strip()
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in ("png", "jpg", "webp"):
        raise HTTPException(status_code=400, detail="Format output harus PNG, JPG, atau WEBP.")

    quality = max(60, min(100, int(quality)))
    face_weight = max(0.1, min(1.0, float(face_weight)))

    job_id = uuid.uuid4().hex
    job_dir = settings.storage_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    max_bytes = settings.max_file_mb * 1024 * 1024
    job_items: List[JobItem] = []

    try:
        for idx, up in enumerate(files):
            content = await up.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"File '{up.filename}' kosong.")
            if len(content) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{up.filename}' melebihi batas {settings.max_file_mb} MB.",
                )

            item_id = f"item_{idx + 1}_{uuid.uuid4().hex[:6]}"
            safe_name = _safe_filename(up.filename or f"image_{idx + 1}.png")
            input_path = job_dir / f"{item_id}_input_{safe_name}"
            input_path.write_bytes(content)

            # Validate actual image bytes & dimensions
            try:
                with Image.open(input_path) as im:
                    im.verify()
                with Image.open(input_path) as im2:
                    w, h = im2.size
            except Exception:
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{up.filename}' bukan gambar yang valid.",
                )

            if max(w, h) > settings.max_input_px:
                raise HTTPException(
                    status_code=400,
                    detail=f"Gambar '{up.filename}' ({w}×{h}) melebihi batas sisi {settings.max_input_px}px.",
                )
            out_mp = (w * scale * h * scale) / 1_000_000.0
            if out_mp > settings.max_output_mp:
                raise HTTPException(
                    status_code=400,
                    detail=f"Output '{up.filename}' ({w * scale}×{h * scale}, {out_mp:.1f} MP) melebihi batas {settings.max_output_mp} MP.",
                )

            orig_preview_path = job_dir / f"{item_id}_orig.png"
            output_path = job_dir / f"{item_id}_out.{fmt}"
            job_items.append(
                JobItem(
                    item_id=item_id,
                    filename=safe_name,
                    input_path=input_path,
                    orig_preview_path=orig_preview_path,
                    output_path=output_path,
                    orig_size_bytes=len(content),
                    orig_width=w,
                    orig_height=h,
                )
            )
    except HTTPException:
        import shutil
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    job_settings = JobSettings(
        scale=scale,
        mode=mode,
        face_enhance=face_enhance,
        face_weight=face_weight,
        output_format=fmt,
        quality=quality,
        strip_metadata=strip_metadata,
    )
    job = job_manager.create_job(job_id, job_dir, job_settings, job_items)
    return job.to_dict()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan atau sudah kedaluwarsa.")
    return job.to_dict()


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")

    async def event_stream():
        q = job_manager.subscribe(job)
        try:
            # Send immediate snapshot
            yield f"data: {json.dumps(job.to_dict())}\n\n"
            if job.status in ("done", "partial", "error", "cancelled"):
                return

            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {payload}\n\n"
                    parsed = json.loads(payload)
                    if parsed.get("status") in ("done", "partial", "error", "cancelled"):
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            job_manager.unsubscribe(job, q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = job_manager.cancel_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
    return job.to_dict()


def _find_item(job_id: str, item_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
    for item in job.items:
        if item.item_id == item_id:
            return job, item
    raise HTTPException(status_code=404, detail="Item tidak ditemukan.")


@app.get("/api/jobs/{job_id}/items/{item_id}/original")
async def get_item_original(job_id: str, item_id: str):
    _, item = _find_item(job_id, item_id)
    if not item.orig_preview_path.exists():
        raise HTTPException(status_code=404, detail="Preview original belum tersedia.")
    return FileResponse(item.orig_preview_path, media_type="image/png")


@app.get("/api/jobs/{job_id}/items/{item_id}/result")
async def get_item_result(job_id: str, item_id: str):
    job, item = _find_item(job_id, item_id)
    if item.status != "done" or not item.output_path.exists():
        raise HTTPException(status_code=404, detail="Hasil upscale belum tersedia.")
    return FileResponse(
        item.output_path,
        media_type=_media_type_for_format(job.settings.output_format),
    )


@app.get("/api/jobs/{job_id}/items/{item_id}/download")
async def download_item(job_id: str, item_id: str):
    job, item = _find_item(job_id, item_id)
    if item.status != "done" or not item.output_path.exists():
        raise HTTPException(status_code=404, detail="File hasil belum tersedia.")
    ext = job.settings.output_format
    dl_name = f"{Path(item.filename).stem}_{job.settings.scale}x.{ext}"
    return FileResponse(
        item.output_path,
        media_type=_media_type_for_format(ext),
        filename=dl_name,
    )


@app.get("/api/jobs/{job_id}/download-all")
async def download_all(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
    done_items = [it for it in job.items if it.status == "done" and it.output_path.exists()]
    if not done_items:
        raise HTTPException(status_code=404, detail="Belum ada gambar yang selesai di-upscale.")
    zip_path = job_manager.build_batch_zip(job)
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=zip_path.name,
    )
