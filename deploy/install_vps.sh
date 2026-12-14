#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/image-upscaler"

echo "=== [1/5] Install system packages ==="
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip nginx libgl1 libglib2.0-0

echo "=== [2/5] Prepare directory & Python venv ==="
sudo mkdir -p "$APP_DIR"
sudo chown -R "$USER":"$USER" "$APP_DIR"
cd "$APP_DIR"

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example — silakan sesuaikan UPSCALE_THREADS dan batas RAM."
fi

echo "=== [3/5] Download default fast ONNX models ==="
python scripts/download_models.py --default

echo "=== [4/5] Set permissions for www-data ==="
sudo chown -R www-data:www-data "$APP_DIR"

echo "=== [5/5] Install systemd & Nginx config ==="
sudo cp deploy/upscale.service /etc/systemd/system/upscale.service
sudo systemctl daemon-reload
sudo systemctl enable --now upscale

echo "Selesai! Langkah berikutnya:"
echo "1. Edit server_name di deploy/nginx.conf lalu copy ke /etc/nginx/sites-available/upscale"
echo "2. sudo ln -s /etc/nginx/sites-available/upscale /etc/nginx/sites-enabled/"
echo "3. sudo nginx -t && sudo systemctl reload nginx"
echo "4. Pasang HTTPS gratis: sudo apt install certbot python3-certbot-nginx && sudo certbot --nginx -d domainkamu.com"
