import hmac
import json
import mimetypes
import os
import shutil
import tempfile
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from remove_gemini_batch import clean_image_array
from remove_gemini_video import VIDEO_EXTENSIONS, clean_video_file

APP_DIR = Path(__file__).parent
INDEX_FILE = APP_DIR / "index.html"
JOBS_ROOT = Path(tempfile.gettempdir()) / "cleancut_studio_jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
HOST = os.environ.get("HOST", os.environ.get("WATERMARK_APP_HOST", "0.0.0.0"))
PORT = int(os.environ.get("PORT", os.environ.get("WATERMARK_APP_PORT", "8765")))

MAX_UPLOAD_MB = max(1, int(os.environ.get("MAX_UPLOAD_MB", "50")))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_VIDEO_SECONDS = max(1, int(os.environ.get("MAX_VIDEO_SECONDS", "30")))
MAX_WORKERS = max(1, int(os.environ.get("MAX_WORKERS", "1")))
MAX_QUEUE_DEPTH = max(2, int(os.environ.get("MAX_QUEUE_DEPTH", "10")))
JOB_TTL_SECONDS = max(300, int(os.environ.get("JOB_TTL_SECONDS", "1800")))

ACCESS_PASSCODE = os.environ.get("ACCESS_PASSCODE", "").strip()
UNLIMITED_PASSCODE = os.environ.get("UNLIMITED_PASSCODE", "").strip()
FREE_DAILY_CREDITS = max(0, int(os.environ.get("FREE_DAILY_CREDITS", "10")))

JOBS = {}
JOBS_LOCK = threading.Lock()
JOB_SEMAPHORE = threading.Semaphore(MAX_WORKERS)
CLIENT_USAGE = {}


def _get_client_key(headers, client_addr):
    fwd = headers.get("X-Forwarded-For", "").strip()
    if fwd:
        return fwd.split(",")[0].strip()
    if client_addr and client_addr[0]:
        return str(client_addr[0])
    return "unknown"


def _authorize_client(headers, client_addr):
    """Verify optional passcode and return (ok, http_status, info_or_err)."""
    passcode = headers.get("X-Passcode", "").strip()
    unlimited = bool(UNLIMITED_PASSCODE and passcode and hmac.compare_digest(passcode, UNLIMITED_PASSCODE))

    if ACCESS_PASSCODE and not unlimited:
        if not passcode or not hmac.compare_digest(passcode, ACCESS_PASSCODE):
            return False, HTTPStatus.UNAUTHORIZED, {
                "error": "Valid tester passcode required.",
                "passcode_required": True,
            }

    client_key = _get_client_key(headers, client_addr)
    now = time.time()
    with JOBS_LOCK:
        entry = CLIENT_USAGE.get(client_key)
        if not entry or now - entry["window_start"] > 86400:
            entry = {"window_start": now, "used": 0, "reserved": 0}
            CLIENT_USAGE[client_key] = entry

        in_use = entry["used"] + entry["reserved"]
        remaining = None if (unlimited or FREE_DAILY_CREDITS == 0) else max(0, FREE_DAILY_CREDITS - in_use)

        if not unlimited and FREE_DAILY_CREDITS > 0 and in_use >= FREE_DAILY_CREDITS:
            return False, HTTPStatus.TOO_MANY_REQUESTS, {
                "error": f"Free daily testing limit ({FREE_DAILY_CREDITS} cleanups) reached. Try again later or use an unlimited tester passcode.",
                "credits_remaining": 0,
            }

        return True, HTTPStatus.OK, {
            "client_key": client_key,
            "unlimited": unlimited,
            "credits_remaining": remaining,
        }


def _reserve_credit(client_key, unlimited):
    if unlimited or FREE_DAILY_CREDITS == 0:
        return
    with JOBS_LOCK:
        entry = CLIENT_USAGE.get(client_key)
        if entry:
            entry["reserved"] += 1


def _finalize_credit(client_key, unlimited, consume):
    if unlimited or FREE_DAILY_CREDITS == 0:
        return
    with JOBS_LOCK:
        entry = CLIENT_USAGE.get(client_key)
        if not entry:
            return
        if entry["reserved"] > 0:
            entry["reserved"] -= 1
        if consume:
            entry["used"] += 1


def cleanup_old_jobs(max_age_seconds=JOB_TTL_SECONDS):
    now = time.time()
    with JOBS_LOCK:
        stale = [
            jid for jid, info in JOBS.items()
            if info.get("status") != "processing" and (now - info["created_at"] > max_age_seconds)
        ]
        for jid in stale:
            job_dir = JOBS[jid].get("dir")
            JOBS.pop(jid, None)
            if job_dir and Path(job_dir).exists():
                shutil.rmtree(job_dir, ignore_errors=True)

        tracked_dirs = {info.get("dir") for info in JOBS.values()}

    # Remove orphaned directories left from previous process runs
    if JOBS_ROOT.exists():
        for child in JOBS_ROOT.iterdir():
            if not child.is_dir() or str(child) in tracked_dirs:
                continue
            try:
                if now - child.stat().st_mtime > max_age_seconds:
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass


def clean_image_file(input_path, output_path):
    img = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Cannot decode image: {input_path.name}")

    if len(img.shape) == 3 and img.shape[2] == 4:
        color = img[:, :, :3]
        alpha = img[:, :, 3]
    elif len(img.shape) == 2:
        color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = None
    else:
        color = img
        alpha = None

    cleaned, cleaned_alpha, detections = clean_image_array(
        color,
        alpha_channel=alpha,
        return_alpha=True,
    )
    if not detections:
        return {"detected": False, "count": 0, "confidence": []}

    if cleaned_alpha is not None:
        cleaned = np.dstack((cleaned, cleaned_alpha))

    if not cv2.imwrite(str(output_path), cleaned):
        raise RuntimeError("Failed to save cleaned image.")

    return {
        "detected": True,
        "width": int(color.shape[1]),
        "height": int(color.shape[0]),
        "count": len(detections),
        "confidence": [round(float(s), 2) for s, *_ in detections],
    }


def run_job(job_id, input_path, output_path, mode, client_key, unlimited):
    def progress_cb(stage, current, total):
        pct = 10
        if total > 0:
            if stage == "Detecting watermark":
                pct = 6
            elif stage == "Tracking watermark":
                pct = 9
            elif stage == "Unblending watermark":
                pct = 10 + int((current / total) * 32)
            elif stage == "Refining texture":
                pct = 42 + int((current / total) * 28)
            elif stage == "Flow propagation":
                pct = 70 + int((current / total) * 10)
            elif stage == "AI texture repair":
                pct = 80 + int((current / total) * 10)
            elif stage == "Encoding MP4":
                pct = 91
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["stage"] = f"{stage} ({current}/{total})" if total > 1 and current > 0 else stage
                JOBS[job_id]["progress"] = pct

    consumed = False
    try:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["stage"] = "Waiting in queue..."
                JOBS[job_id]["progress"] = 3

        with JOB_SEMAPHORE:
            ext = input_path.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                progress_cb("Removing watermark from image", 1, 1)
                stats = clean_image_file(input_path, output_path)
            else:
                stats = clean_video_file(
                    input_path,
                    output_path,
                    mode=mode,
                    progress_cb=progress_cb,
                    max_seconds=MAX_VIDEO_SECONDS,
                )

            with JOBS_LOCK:
                if job_id not in JOBS:
                    return
                if not stats["detected"]:
                    JOBS[job_id]["status"] = "no_watermark"
                    JOBS[job_id]["progress"] = 100
                    JOBS[job_id]["stage"] = "No watermark found"
                    JOBS[job_id]["stats"] = stats
                else:
                    consumed = True
                    JOBS[job_id]["status"] = "done"
                    JOBS[job_id]["progress"] = 100
                    JOBS[job_id]["stage"] = "Completed"
                    JOBS[job_id]["stats"] = stats
    except Exception as exc:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["error"] = str(exc)
    finally:
        _finalize_credit(client_key, unlimited, consume=consumed)


class WatermarkHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, path, download_name=None):
        if not path.exists():
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return

        file_size = path.stat().st_size
        mime_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        range_header = self.headers.get("Range")

        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
            parts = spec.split("-")
            if parts[0]:
                start = int(parts[0])
            if len(parts) > 1 and parts[1]:
                end = min(int(parts[1]), file_size - 1)
            if start > end or start >= file_size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mime_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        if download_name:
            encoded = urllib.parse.quote(download_name)
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{download_name}"; filename*=UTF-8\'\'{encoded}',
            )
        self.end_headers()

        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route == "/" or route == "/index.html":
            html = INDEX_FILE.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(html)
            return

        if route == "/health":
            with JOBS_LOCK:
                active = sum(1 for j in JOBS.values() if j.get("status") == "processing")
            self.send_json(HTTPStatus.OK, {
                "ok": True,
                "active_jobs": active,
                "max_workers": MAX_WORKERS,
                "max_upload_mb": MAX_UPLOAD_MB,
                "max_video_seconds": MAX_VIDEO_SECONDS,
            })
            return

        if route == "/api/config":
            ok, status, info = _authorize_client(self.headers, self.client_address)
            payload = {
                "app_name": "CleanCut Studio",
                "max_upload_mb": MAX_UPLOAD_MB,
                "max_video_seconds": MAX_VIDEO_SECONDS,
                "max_workers": MAX_WORKERS,
                "passcode_required": bool(ACCESS_PASSCODE),
                "free_daily_credits": FREE_DAILY_CREDITS,
                "authorized": ok,
                "unlimited": info.get("unlimited", False) if ok else False,
                "credits_remaining": info.get("credits_remaining") if ok else (0 if status == HTTPStatus.TOO_MANY_REQUESTS else None),
            }
            self.send_json(HTTPStatus.OK, payload)
            return

        if route.startswith("/api/status/"):
            cleanup_old_jobs()
            job_id = route.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                snapshot = dict(job) if job else None
            if not snapshot:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                return
            snapshot.pop("dir", None)
            snapshot.pop("output_path", None)
            self.send_json(HTTPStatus.OK, snapshot)
            return

        if route.startswith("/api/preview/") or route.startswith("/api/download/"):
            is_download = route.startswith("/api/download/")
            job_id = route.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                output_path = Path(job["output_path"]) if job and job.get("output_path") else None
                output_name = job.get("output_name") if job else None
            if not output_path or not output_path.exists():
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Converted file not ready"})
                return
            self.serve_file(output_path, download_name=output_name if is_download else None)
            return

        self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/upload":
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        cleanup_old_jobs()

        ok, auth_status, auth_info = _authorize_client(self.headers, self.client_address)
        if not ok:
            self.send_json(auth_status, auth_info)
            return

        with JOBS_LOCK:
            active_jobs = sum(1 for j in JOBS.values() if j.get("status") == "processing")
        if active_jobs >= MAX_QUEUE_DEPTH:
            self.send_json(
                HTTPStatus.TOO_MANY_REQUESTS,
                {"error": "Server queue is busy. Please retry in a minute."},
            )
            return

        raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "upload.mp4"))
        safe_name = Path(raw_name).name or "upload.mp4"
        ext = Path(safe_name).suffix.lower()
        if ext not in VIDEO_EXTENSIONS and ext not in IMAGE_EXTENSIONS:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unsupported file format: {ext}"})
            return

        mode = self.headers.get("X-Mode", "auto").strip().lower()
        if mode not in {"auto", "inpaint"}:
            mode = "auto"

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0

        if content_length <= 0:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty upload body"})
            return

        if content_length > MAX_UPLOAD_BYTES:
            self.send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"File too large. Maximum allowed upload is {MAX_UPLOAD_MB} MB."},
            )
            return

        job_id = uuid.uuid4().hex[:12]
        job_dir = JOBS_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        input_path = job_dir / f"input{ext}"
        out_ext = ext if ext in IMAGE_EXTENSIONS else ".mp4"
        output_name = f"{Path(safe_name).stem}_cleaned{out_ext}"
        output_path = job_dir / f"output{out_ext}"

        remaining = content_length
        bytes_written = 0
        with input_path.open("wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_BYTES:
                    break
                f.write(chunk)
                remaining -= len(chunk)

        if bytes_written > MAX_UPLOAD_BYTES:
            shutil.rmtree(job_dir, ignore_errors=True)
            self.send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"File too large. Maximum allowed upload is {MAX_UPLOAD_MB} MB."},
            )
            return

        if remaining > 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete upload"})
            return

        client_key = auth_info["client_key"]
        unlimited = auth_info["unlimited"]
        _reserve_credit(client_key, unlimited)

        with JOBS_LOCK:
            JOBS[job_id] = {
                "job_id": job_id,
                "status": "processing",
                "stage": "Queued...",
                "progress": 3,
                "output_name": output_name,
                "output_path": str(output_path),
                "dir": str(job_dir),
                "created_at": time.time(),
            }

        thread = threading.Thread(
            target=run_job,
            args=(job_id, input_path, output_path, mode, client_key, unlimited),
            daemon=True,
        )
        thread.start()

        self.send_json(HTTPStatus.OK, {"job_id": job_id, "output_name": output_name})


class ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"


def main():
    server = ExclusiveHTTPServer((HOST, PORT), WatermarkHandler)
    print(f"CleanCut Studio running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
