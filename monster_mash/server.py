"""Local web server for the Python Monster Mash editor."""

from __future__ import annotations

import json
import mimetypes
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

from .document import SketchDocument

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DOC = SketchDocument()


def _json(handler: BaseHTTPRequestHandler, payload: Dict[str, Any], status: int = 200) -> None:
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        print("[monster-mash]", fmt % args)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            if DOC.model is None:
                _json(self, {"ready": False, "strokes": len(DOC.strokes)})
            else:
                payload = DOC.mesh_payload()
                payload["ready"] = True
                _json(self, payload)
            return
        if path == "/":
            path = "/index.html"
        target = (WEB / path.lstrip("/")).resolve()
        if WEB not in target.parents and target != WEB:
            self.send_error(403)
            return
        if not target.is_file():
            self.send_error(404)
            return
        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            _json(self, {"error": "invalid json"}, 400)
            return
        try:
            if path == "/api/stroke":
                DOC.add_stroke(body.get("points", []), behind=bool(body.get("behind")), closed=body.get("closed"))
                _json(self, {"ok": True, "strokes": len(DOC.strokes)})
                return
            if path == "/api/clear":
                DOC.clear()
                _json(self, {"ok": True})
                return
            if path == "/api/inflate":
                DOC.inflate()
                payload = DOC.mesh_payload()
                payload["ready"] = True
                _json(self, payload)
                return
            if path == "/api/pin":
                pin = DOC.add_pin(float(body["x"]), float(body["y"]))
                if pin is None:
                    _json(self, {"error": "no vertex nearby"}, 400)
                    return
                _json(self, {"vertex": pin.vertex, "x": pin.x, "y": DOC.height - pin.y})
                return
            if path == "/api/drag":
                DOC.move_pin(int(body["vertex"]), float(body["x"]), float(body["y"]))
                payload = DOC.mesh_payload()
                payload["ready"] = True
                _json(self, payload)
                return
            if path == "/api/record":
                if body.get("on"):
                    DOC.start_recording()
                else:
                    DOC.stop_recording()
                _json(self, {"recording": DOC.recording, "frames": len(DOC.frames)})
                return
            if path == "/api/export":
                kind = body.get("kind", "obj")
                out_dir = Path(tempfile.gettempdir()) / "monster_mash_python"
                out_dir.mkdir(parents=True, exist_ok=True)
                if kind == "glb":
                    exported = DOC.export_glb(str(out_dir / "model.glb"))
                elif kind == "anim":
                    exported = DOC.export_animation(str(out_dir / "animation"))
                else:
                    exported = DOC.export_obj(str(out_dir / "model.obj"))
                _json(self, {"path": exported})
                return
            _json(self, {"error": "unknown endpoint"}, 404)
        except Exception as exc:
            _json(self, {"error": str(exc)}, 500)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Monster Mash Python: http://{host}:{port}")
    server.serve_forever()
