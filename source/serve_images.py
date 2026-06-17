#!/usr/bin/env python
"""outputs/images 를 CORS 허용으로 서빙 (Label Studio 이미지 로딩용).

  python serve_images.py            # 0.0.0.0:8081 에서 outputs/images 서빙
Label Studio 가 캔버스로 이미지를 읽으므로 CORS 헤더(Access-Control-Allow-Origin:*)가 필요.
"""
import http.server, os, socketserver
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "outputs" / "images"
PORT = int(os.environ.get("IMG_PORT", "8081"))


class CORSHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass  # 조용히


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    print(f"이미지 서빙: {ROOT}  ->  http://localhost:{PORT}/")
    with Server(("0.0.0.0", PORT), CORSHandler) as httpd:
        httpd.serve_forever()
