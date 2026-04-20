from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.service import GraduateAssistant  # noqa: E402


STATIC_DIR = ROOT_DIR / "static"
assistant = GraduateAssistant()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "GraduateAssistant/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._json(
                {
                    "ok": True,
                    "knowledge_count": len(assistant.chunks),
                    "llm_enabled": assistant.config.llm.enabled or assistant.local_model.enabled,
                    "local_model_enabled": assistant.local_model.enabled,
                    "local_model": assistant.local_model.model_name,
                    "assistant_name": assistant.config.assistant_name,
                    "answer_mode": assistant.config.answer_mode,
                }
            )
            return

        if parsed.path == "/api/sources":
            self._json({"sources": sorted({chunk.source_path for chunk in assistant.chunks})})
            return

        if parsed.path in ("/", "/index.html"):
            self._file(STATIC_DIR / "index.html")
            return

        requested = (STATIC_DIR / parsed.path.lstrip("/")).resolve()
        if requested.is_file() and STATIC_DIR in requested.parents:
            self._file(requested)
            return

        self._json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/chat":
            payload = self._read_json()
            answer = assistant.answer(
                question=str(payload.get("message", "")),
                role=str(payload.get("role", "student")),
            )
            self._json(answer.to_dict())
            return

        if parsed.path == "/api/rebuild":
            assistant.rebuild()
            self._json({"ok": True, "knowledge_count": len(assistant.chunks)})
            return

        self._json({"error": "not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def _json(self, data: dict[str, object], status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path) -> None:
        if not path.exists():
            self._json({"error": "not found"}, status=404)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix.lower() in {".html", ".css", ".js"}:
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the graduate policy assistant web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    print(f"Graduate assistant is running at http://{args.host}:{args.port}")
    print(f"Knowledge chunks loaded: {len(assistant.chunks)}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
