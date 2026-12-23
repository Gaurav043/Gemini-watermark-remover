# CleanCut Studio — Web SaaS Watermark Remover

Lightweight pure-Python HTTP service (no Docker required) for removing corner watermarks and overlays from videos and images using temporal optical-flow blending, neural MI-GAN AI inpainting (`models/migan_pipeline_v2.onnx`), and bundled static FFmpeg (`imageio-ffmpeg`).

## Server Limits & Safeguards

| Setting | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Network interface to bind |
| `PORT` | `8765` | HTTP port (`Render` sets `PORT` automatically) |
| `MAX_UPLOAD_MB` | `50` | Maximum uploaded file size in MB (`413` if exceeded) |
| `MAX_VIDEO_SECONDS` | `30` | Maximum video duration in seconds |
| `MAX_WORKERS` | `1` | Concurrent video processing jobs (`JOB_SEMAPHORE`) |
| `MAX_QUEUE_DEPTH` | `10` | Maximum queued + active jobs before `429` |
| `JOB_TTL_SECONDS` | `1800` | Temp job directory auto-expiry in seconds (30 min) |
| `FREE_DAILY_CREDITS` | `10` | Free successful jobs per client IP per UTC day (`0` = unlimited) |
| `ACCESS_PASSCODE` | *(empty)* | Optional passcode required in `X-Passcode` for beta testing |
| `UNLIMITED_PASSCODE` | *(empty)* | Optional passcode that bypasses `FREE_DAILY_CREDITS` |

## Deploy Without Docker

### 1. Render (Native Python 3 Web Service)
1. Push the app files (`requirements.txt`, `watermark_app.py`, `remove_gemini_video.py`, `remove_gemini_batch.py`, `ai_inpaint.py`, `index.html`, `models/migan_pipeline_v2.onnx`, `.gitignore`) to GitHub or GitLab.
2. In Render, click **New + -> Web Service** and connect your repository.
3. Render automatically selects **Python 3** (no `Dockerfile` needed) and uses:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python watermark_app.py`
   - **Health Check Path:** `/health`
4. Leave `PORT` unset in Render Environment variables (Render injects `PORT` dynamically, and `watermark_app.py` binds to `0.0.0.0:$PORT`). Optionally add `ACCESS_PASSCODE`, `UNLIMITED_PASSCODE`, `FREE_DAILY_CREDITS`, or `PYTHON_VERSION` (e.g. `3.12.11`).

> **Notes for Render:**
> - `opencv-python-headless` and `imageio-ffmpeg` work directly on Render's Python runtime without `apt-get` or Docker (`ffmpeg` is bundled automatically by `imageio-ffmpeg`).
> - **RAM Sizing:** Render Free (`512 MB RAM`) is suitable for images and short low-resolution clips. Full `1080p` videos currently buffer frames in RAM (~2+ GB for ~5s 1080p), so HD video production needs `2–4 GB+` RAM (`Standard` / `Pro` on Render or a higher-RAM VPS).

### 2. Local / Linux VPS (Python venv, No Docker)
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python watermark_app.py
```
The server starts on `http://127.0.0.1:8765` (check health at `GET /health`).
