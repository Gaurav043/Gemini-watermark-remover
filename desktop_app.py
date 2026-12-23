import shutil
import threading
from pathlib import Path

import webview

from watermark_app import (
    HOST,
    JOBS,
    JOBS_LOCK,
    ExclusiveHTTPServer,
    WatermarkHandler,
)


class DesktopApi:
    """Native file save bridge for the desktop WebView2 window."""

    def __init__(self):
        self._window = None

    def save_cleaned(self, job_id):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            output_path = Path(job["output_path"]) if job and job.get("output_path") else None
            output_name = job.get("output_name") if job else "cleaned_output.mp4"

        if not output_path or not output_path.exists():
            return {"saved": False, "error": "Converted file not found."}

        ext = output_path.suffix.lower().lstrip(".")
        file_types = (
            f"{ext.upper()} Files (*.{ext})",
            "All Files (*.*)",
        )
        win = self._window or (webview.windows[0] if webview.windows else None)
        if win is None:
            return {"saved": False, "error": "Desktop window is unavailable."}

        result = win.create_file_dialog(
            webview.FileDialog.SAVE,
            save_filename=output_name,
            file_types=file_types,
        )
        if not result:
            return {"saved": False}

        dest_path = result[0] if isinstance(result, (list, tuple)) else result
        shutil.copy2(output_path, dest_path)
        return {"saved": True, "path": str(dest_path)}


def main():
    bind_host = "127.0.0.1" if HOST == "0.0.0.0" else HOST
    server = ExclusiveHTTPServer((bind_host, 0), WatermarkHandler)
    port = server.server_address[1]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    webview.settings["ALLOW_DOWNLOADS"] = True
    api = DesktopApi()
    window = webview.create_window(
        "CleanCut Studio",
        f"http://{bind_host}:{port}",
        width=1080,
        height=840,
        min_size=(760, 620),
        background_color="#0c0d10",
        js_api=api,
    )
    api._window = window

    try:
        webview.start()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
