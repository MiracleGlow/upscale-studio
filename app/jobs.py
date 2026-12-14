"""In-memory async job queue, SSE broadcasting, ZIP builder, and TTL cleanup."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from app.config import settings
from app.engine.tiling import JobCancelledError
from app.engine.upscaler import process_image


@dataclass
class JobSettings:
    scale: int = 4
    mode: str = "turbo"
    face_enhance: bool = False
    face_weight: float = 0.75
    output_format: str = "png"
    quality: int = 92
    strip_metadata: bool = True


@dataclass
class JobItem:
    item_id: str
    filename: str
    input_path: Path
    orig_preview_path: Path
    output_path: Path
    orig_size_bytes: int
    status: str = "queued"  # queued | processing | done | error | cancelled
    stage: str = "queued"
    progress: int = 0
    message: str = "Menunggu antrian..."
    orig_width: int = 0
    orig_height: int = 0
    out_width: int = 0
    out_height: int = 0
    out_size_bytes: int = 0
    faces_enhanced: int = 0
    elapsed_sec: float = 0.0
    error: Optional[str] = None

    def to_dict(self, job_id: str) -> dict:
        return {
            "item_id": self.item_id,
            "filename": self.filename,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "orig_width": self.orig_width,
            "orig_height": self.orig_height,
            "orig_size_bytes": self.orig_size_bytes,
            "out_width": self.out_width,
            "out_height": self.out_height,
            "out_size_bytes": self.out_size_bytes,
            "faces_enhanced": self.faces_enhanced,
            "elapsed_sec": self.elapsed_sec,
            "error": self.error,
            "original_url": f"/api/jobs/{job_id}/items/{self.item_id}/original" if self.orig_preview_path.exists() else None,
            "result_url": f"/api/jobs/{job_id}/items/{self.item_id}/result" if self.status == "done" else None,
            "download_url": f"/api/jobs/{job_id}/items/{self.item_id}/download" if self.status == "done" else None,
        }


@dataclass
class Job:
    job_id: str
    job_dir: Path
    settings: JobSettings
    items: List[JobItem]
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    status: str = "queued"  # queued | processing | done | partial | error | cancelled
    cancel_event: threading.Event = field(default_factory=threading.Event)
    subscribers: List[asyncio.Queue] = field(default_factory=list)

    def overall_progress(self) -> int:
        if not self.items:
            return 0
        total = sum(
            100 if it.status in ("done", "error", "cancelled") else it.progress
            for it in self.items
        )
        return int(total / len(self.items))

    def to_dict(self) -> dict:
        done_count = sum(1 for it in self.items if it.status == "done")
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": self.overall_progress(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "settings": {
                "scale": self.settings.scale,
                "mode": self.settings.mode,
                "face_enhance": self.settings.face_enhance,
                "face_weight": self.settings.face_weight,
                "output_format": self.settings.output_format,
                "quality": self.settings.quality,
                "strip_metadata": self.settings.strip_metadata,
            },
            "items": [it.to_dict(self.job_id) for it in self.items],
            "download_all_url": f"/api/jobs/{self.job_id}/download-all" if done_count > 0 and self.status in ("done", "partial") else None,
        }


class JobManager:
    def __init__(self) -> None:
        self.jobs: Dict[str, Job] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.executor = ThreadPoolExecutor(max_workers=settings.max_concurrent_jobs, thread_name_prefix="upscale")
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._worker_tasks: List[asyncio.Task] = []
        self._cleanup_task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        for idx in range(settings.max_concurrent_jobs):
            self._worker_tasks.append(asyncio.create_task(self._worker_loop(idx)))
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop(self) -> None:
        for task in self._worker_tasks:
            task.cancel()
        if self._cleanup_task:
            self._cleanup_task.cancel()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        if self._cleanup_task:
            await asyncio.gather(self._cleanup_task, return_exceptions=True)
        self._worker_tasks.clear()
        self._cleanup_task = None
        self.executor.shutdown(wait=False, cancel_futures=True)

    def create_job(self, job_id: str, job_dir: Path, job_settings: JobSettings, items: List[JobItem]) -> Job:
        job = Job(job_id=job_id, job_dir=job_dir, settings=job_settings, items=items)
        self.jobs[job_id] = job
        self.queue.put_nowait(job_id)
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def cancel_job(self, job_id: str) -> Optional[Job]:
        job = self.jobs.get(job_id)
        if not job:
            return None
        job.cancel_event.set()
        if job.status == "queued":
            job.status = "cancelled"
            for item in job.items:
                if item.status == "queued":
                    item.status = "cancelled"
                    item.stage = "cancelled"
                    item.message = "Dibatalkan."
            job.updated_at = time.time()
            self._broadcast(job)
        return job

    def subscribe(self, job: Job) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        job.subscribers.append(q)
        return q

    def unsubscribe(self, job: Job, q: asyncio.Queue) -> None:
        if q in job.subscribers:
            job.subscribers.remove(q)

    def _broadcast(self, job: Job) -> None:
        payload = json.dumps(job.to_dict())
        for q in list(job.subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _broadcast_threadsafe(self, job: Job) -> None:
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._broadcast, job)

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                job = self.jobs.get(job_id)
                if not job or job.cancel_event.is_set() or job.status == "cancelled":
                    continue
                await self._run_job(job)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            finally:
                self.queue.task_done()

    async def _run_job(self, job: Job) -> None:
        loop = asyncio.get_running_loop()
        job.status = "processing"
        job.updated_at = time.time()
        self._broadcast(job)

        for item in job.items:
            if job.cancel_event.is_set():
                item.status = "cancelled"
                item.stage = "cancelled"
                item.message = "Dibatalkan."
                continue

            item.status = "processing"
            item.stage = "preparing"
            item.progress = 1
            item.message = "Memulai..."
            job.updated_at = time.time()
            self._broadcast(job)

            def _run_item_sync(it: JobItem = item) -> None:
                last_emit = 0.0

                def _progress_cb(stage: str, pct: int, msg: str) -> None:
                    nonlocal last_emit
                    it.stage = stage
                    it.progress = pct
                    it.message = msg
                    job.updated_at = time.time()
                    now = time.monotonic()
                    if now - last_emit >= 0.12 or pct in (0, 100):
                        last_emit = now
                        self._broadcast_threadsafe(job)

                res = process_image(
                    input_path=it.input_path,
                    orig_preview_path=it.orig_preview_path,
                    output_path=it.output_path,
                    scale=job.settings.scale,
                    mode=job.settings.mode,
                    face_enhance=job.settings.face_enhance,
                    face_weight=job.settings.face_weight,
                    output_format=job.settings.output_format,
                    quality=job.settings.quality,
                    strip_metadata=job.settings.strip_metadata,
                    progress_cb=_progress_cb,
                    cancel_check=job.cancel_event.is_set,
                )
                it.orig_width = res.orig_width
                it.orig_height = res.orig_height
                it.out_width = res.out_width
                it.out_height = res.out_height
                it.out_size_bytes = res.out_size_bytes
                it.faces_enhanced = res.faces_enhanced
                it.elapsed_sec = res.elapsed_sec

            try:
                await loop.run_in_executor(self.executor, _run_item_sync)
                item.status = "done"
                item.stage = "done"
                item.progress = 100
                item.message = "Selesai!"
            except JobCancelledError:
                item.status = "cancelled"
                item.stage = "cancelled"
                item.message = "Dibatalkan oleh pengguna."
            except Exception as exc:
                item.status = "error"
                item.stage = "error"
                item.error = str(exc)
                item.message = f"Gagal: {exc}"

            job.updated_at = time.time()
            self._broadcast(job)

        statuses = {it.status for it in job.items}
        if job.cancel_event.is_set() and "done" not in statuses:
            job.status = "cancelled"
        elif statuses == {"done"}:
            job.status = "done"
        elif "done" in statuses:
            job.status = "partial"
        else:
            job.status = "error"

        job.updated_at = time.time()
        self._broadcast(job)

    async def _cleanup_loop(self) -> None:
        while True:
            await asyncio.sleep(300)
            now = time.time()
            expired = [
                jid
                for jid, job in list(self.jobs.items())
                if job.status in ("done", "partial", "error", "cancelled")
                and (now - job.updated_at) > settings.job_ttl_seconds
            ]
            for jid in expired:
                job = self.jobs.pop(jid, None)
                if job and job.job_dir.exists():
                    shutil.rmtree(job.job_dir, ignore_errors=True)

    def active_counts(self) -> tuple[int, int]:
        active = sum(1 for j in self.jobs.values() if j.status == "processing")
        queued = sum(1 for j in self.jobs.values() if j.status == "queued")
        return active, queued

    def build_batch_zip(self, job: Job) -> Path:
        zip_path = job.job_dir / f"upscaled_{job.settings.scale}x_{job.job_id[:8]}.zip"
        ext = "jpg" if job.settings.output_format == "jpg" else job.settings.output_format
        used_names: Dict[str, int] = {}

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for item in job.items:
                if item.status != "done" or not item.output_path.exists():
                    continue
                stem = Path(item.filename).stem
                base_name = f"{stem}_{job.settings.scale}x.{ext}"
                count = used_names.get(base_name, 0)
                used_names[base_name] = count + 1
                arcname = base_name if count == 0 else f"{stem}_{job.settings.scale}x_{count + 1}.{ext}"
                zf.write(item.output_path, arcname=arcname)
        return zip_path


job_manager = JobManager()
