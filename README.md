# UpscaleStudio AI — Self-Hosted Image Upscaler (2x / 4x)

Aplikasi web AI Image Upscaler self-hosted yang dirancang untuk **kualitas tajam, cepat di CPU VPS Linux (tanpa GPU/Docker)**, dan bebas batas kredit.

## Fitur Utama
- **Perbesaran 2x & 4x** dengan 3 mode model AI ONNX:
  - **Cepat / Turbo** (`4xNomos8k_span_otf_weak` & `2xNomosUni_compact_otf_medium`) — sangat cepat di CPU.
  - **Foto Detail (Ultra)** (`4x-UltraSharpV2_Lite`) — tekstur mikro & ketajaman tinggi.
  - **Anime / Ilustrasi** (`RealESRGAN_x4plus_anime_6B`) — garis bersih & warna rata.
- **Perjelas Wajah (Opsional)** — deteksi wajah otomatis (OpenCV YuNet) + restorasi wajah (`GFPGAN v1.4`) dengan slider kekuatan restorasi.
- **Studio Perbandingan Before/After** — geser tirai, Zoom (`Fit`, `100%`, `200%`, `400%`, scroll mouse), Pan, dan dukungan transparansi PNG/WebP.
- **Batch Upload & Download ZIP** — unggah hingga 10 gambar sekaligus, pantau progres real-time (SSE), unduh satuan atau `.ZIP`.
- **Privasi & Kontrol Output** — pilih format `PNG`, `JPG`, `WebP`, atur kualitas kompresi, dan hapus metadata EXIF/GPS.

---

## Menjalankan Secara Lokal (Windows 11 / PowerShell)

1. Buat virtual environment dan install dependensi:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   py -m pip install --upgrade pip
   py -m pip install -r requirements.txt
   ```
2. Unduh model AI default (~4 MB total):
   ```powershell
   py scripts/download_models.py --default
   ```
   *(Opsional: unduh semua model termasuk `photo_4x`, `anime_4x`, dan `GFPGANv1.4`)*:
   ```powershell
   py scripts/download_models.py --all
   ```
3. Jalankan server:
   ```powershell
   py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
4. Buka browser ke `http://127.0.0.1:8000`.

---

## Deploy Native di VPS Linux (Ubuntu/Debian + systemd + Nginx)

1. Upload folder proyek ini ke `/opt/image-upscaler` di VPS Anda.
2. Jalankan skrip instalasi:
   ```bash
   cd /opt/image-upscaler
   chmod +x deploy/install_vps.sh
   ./deploy/install_vps.sh
   ```
3. Pasang konfigurasi Nginx (`deploy/nginx.conf`):
   ```bash
   sudo nano /opt/image-upscaler/deploy/nginx.conf   # ganti server_name
   sudo cp /opt/image-upscaler/deploy/nginx.conf /etc/nginx/sites-available/upscale
   sudo ln -s /etc/nginx/sites-available/upscale /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   ```
4. Aktifkan HTTPS dengan Certbot:
   ```bash
   sudo apt install -y certbot python3-certbot-nginx
   sudo certbot --nginx -d upscale.domainkamu.com
   ```

---

## Rekomendasi Tuning `.env` untuk VPS CPU

- **VPS 2 vCPU / 2 GB RAM**:
  `UPSCALE_THREADS=2`, `UPSCALE_TILE_SIZE=192`, `UPSCALE_MAX_LOADED_MODELS=1`, `UPSCALE_MAX_CONCURRENT_JOBS=1`
- **VPS 4 vCPU / 4 GB RAM**:
  `UPSCALE_THREADS=4`, `UPSCALE_TILE_SIZE=256`, `UPSCALE_MAX_LOADED_MODELS=2`, `UPSCALE_MAX_CONCURRENT_JOBS=1`
- **VPS 8 vCPU / 8+ GB RAM**:
  `UPSCALE_THREADS=8`, `UPSCALE_TILE_SIZE=384`, `UPSCALE_MAX_LOADED_MODELS=3`, `UPSCALE_MAX_CONCURRENT_JOBS=1`
