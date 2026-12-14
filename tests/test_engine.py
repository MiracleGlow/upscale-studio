"""Unit and integration tests for UpscaleStudio AI engine and FastAPI API."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.engine.upscaler import process_image
from app.main import app


def _make_color_quad_image(w: int = 160, h: int = 160, rgba: bool = False) -> Image.Image:
    """Create a 4-quadrant test image (Red, Green, Blue, White/Transparent) to verify RGB fidelity."""
    arr = np.zeros((h, w, 4 if rgba else 3), dtype=np.uint8)
    hw, hh = w // 2, h // 2
    # Top-left: Red
    arr[:hh, :hw, :3] = [240, 20, 20]
    # Top-right: Green
    arr[:hh, hw:, :3] = [20, 220, 20]
    # Bottom-left: Blue
    arr[hh:, :hw, :3] = [20, 20, 240]
    # Bottom-right: Yellow
    arr[hh:, hw:, :3] = [235, 225, 25]

    if rgba:
        arr[:, :, 3] = 255
        arr[hh:, hw:, 3] = 0  # Transparent bottom-right quadrant
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr, mode="RGB")


def _assert_quad_colors(out_img: Image.Image) -> None:
    rgb = np.asarray(out_img.convert("RGB"))
    h, w, _ = rgb.shape
    # Sample centers of each quadrant (away from border/midline)
    tl = rgb[h // 4, w // 4]
    tr = rgb[h // 4, (3 * w) // 4]
    bl = rgb[(3 * h) // 4, w // 4]
    assert tl[0] > 180 and tl[1] < 70 and tl[2] < 70, f"Top-left should be Red, got {tl}"
    assert tr[1] > 170 and tr[0] < 70 and tr[2] < 70, f"Top-right should be Green, got {tr}"
    assert bl[2] > 180 and bl[0] < 70 and bl[1] < 70, f"Bottom-left should be Blue, got {bl}"


def test_turbo_4x_and_2x_tiled_rgb_fidelity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from dataclasses import replace
    from app.engine import upscaler as upscaler_mod

    # Force multi-tile execution on 160x160 image
    monkeypatch.setattr(
        upscaler_mod,
        "settings",
        replace(upscaler_mod.settings, tile_size=96, tile_overlap=16),
    )

    in_path = tmp_path / "in.png"
    _make_color_quad_image(160, 160).save(in_path)

    # 4x
    orig_4x = tmp_path / "orig4.png"
    out_4x = tmp_path / "out4.png"
    res4 = process_image(in_path, orig_4x, out_4x, scale=4, mode="turbo", output_format="png")
    assert (res4.out_width, res4.out_height) == (640, 640)
    with Image.open(out_4x) as im4:
        assert im4.size == (640, 640)
        _assert_quad_colors(im4)

    # 2x
    orig_2x = tmp_path / "orig2.png"
    out_2x = tmp_path / "out2.png"
    res2 = process_image(in_path, orig_2x, out_2x, scale=2, mode="turbo", output_format="png")
    assert (res2.out_width, res2.out_height) == (320, 320)
    with Image.open(out_2x) as im2:
        assert im2.size == (320, 320)
        _assert_quad_colors(im2)


def test_photo_and_anime_modes(tmp_path: Path):
    in_path = tmp_path / "in.png"
    _make_color_quad_image(64, 64).save(in_path)

    for mode in ("photo", "anime"):
        orig_p = tmp_path / f"orig_{mode}.png"
        out_p = tmp_path / f"out_{mode}.png"
        res = process_image(in_path, orig_p, out_p, scale=4, mode=mode, output_format="png")
        assert (res.out_width, res.out_height) == (256, 256)
        with Image.open(out_p) as im:
            assert im.size == (256, 256)
            _assert_quad_colors(im)


def test_rgba_alpha_and_formats(tmp_path: Path):
    in_path = tmp_path / "alpha.png"
    _make_color_quad_image(64, 64, rgba=True).save(in_path)

    # PNG preserves alpha
    out_png = tmp_path / "out.png"
    process_image(in_path, tmp_path / "o1.png", out_png, scale=2, mode="turbo", output_format="png")
    with Image.open(out_png) as im:
        assert im.mode == "RGBA"
        arr = np.asarray(im)
        assert arr[3 * 32, 3 * 32, 3] == 0
        assert arr[16, 16, 3] == 255

    # WebP preserves alpha
    out_webp = tmp_path / "out.webp"
    process_image(in_path, tmp_path / "o2.png", out_webp, scale=2, mode="turbo", output_format="webp", quality=90)
    with Image.open(out_webp) as im:
        assert im.mode == "RGBA"

    # JPG composites alpha onto white
    out_jpg = tmp_path / "out.jpg"
    process_image(in_path, tmp_path / "o3.png", out_jpg, scale=2, mode="turbo", output_format="jpg", quality=92)
    with Image.open(out_jpg) as im:
        assert im.mode == "RGB"
        arr = np.asarray(im)
        assert arr[100, 100, 0] > 235 and arr[100, 100, 1] > 235 and arr[100, 100, 2] > 235


def test_exif_transpose_orientation(tmp_path: Path):
    # Create 80x40 image with EXIF Orientation=6 (Rotate 90 CW -> upright 40x80)
    img = Image.new("RGB", (80, 40), (200, 40, 40))
    exif = img.getexif()
    exif[274] = 6  # Orientation tag
    in_path = tmp_path / "rotated.jpg"
    img.save(in_path, format="JPEG", exif=exif.tobytes())

    orig_p = tmp_path / "orig.png"
    out_p = tmp_path / "out.png"
    res = process_image(in_path, orig_p, out_p, scale=2, mode="turbo", output_format="png")
    assert (res.orig_width, res.orig_height) == (40, 80)
    assert (res.out_width, res.out_height) == (80, 160)
    with Image.open(orig_p) as oim, Image.open(out_p) as rim:
        assert oim.size == (40, 80)
        assert rim.size == (80, 160)


def test_api_end_to_end_and_batch_zip():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        m = client.get("/api/models")
        assert m.status_code == 200
        assert len(m.json()["modes"]) == 3

        # Invalid file rejection
        bad = client.post(
            "/api/jobs",
            files=[("files", ("not_img.txt", b"hello world", "text/plain"))],
            data={"scale": "4", "mode": "turbo"},
        )
        assert bad.status_code == 400

        # Valid batch 2-image upload
        buf1 = io.BytesIO()
        _make_color_quad_image(64, 64).save(buf1, format="PNG")
        buf2 = io.BytesIO()
        _make_color_quad_image(48, 48).save(buf2, format="PNG")

        res = client.post(
            "/api/jobs",
            files=[
                ("files", ("a.png", buf1.getvalue(), "image/png")),
                ("files", ("b.png", buf2.getvalue(), "image/png")),
            ],
            data={"scale": "4", "mode": "turbo", "output_format": "png"},
        )
        assert res.status_code == 201
        job = res.json()
        job_id = job["job_id"]

        # Poll until done
        for _ in range(60):
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            job = r.json()
            if job["status"] in ("done", "partial", "error"):
                break
            time.sleep(0.15)

        assert job["status"] == "done"
        assert len(job["items"]) == 2
        assert job["items"][0]["out_width"] == 256
        assert job["items"][1]["out_width"] == 192

        # Download single result
        dl_res = client.get(job["items"][0]["download_url"])
        assert dl_res.status_code == 200
        with Image.open(io.BytesIO(dl_res.content)) as out_im:
            assert out_im.size == (256, 256)

        # Download batch ZIP
        zip_res = client.get(job["download_all_url"])
        assert zip_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
            names = zf.namelist()
            assert "a_4x.png" in names
            assert "b_4x.png" in names
