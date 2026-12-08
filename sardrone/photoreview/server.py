"""The review page: a small web server that only this computer can reach. No internet needed."""

from __future__ import annotations

import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sardrone.photoreview.review import Review

PAGE = Path(__file__).with_name("page.html")
POLICY = "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"


def make_server(review: Review, port: int = 8793) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, kind: str, status: int = 200, download: str | None = None) -> None:
            body = body.encode() if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", POLICY)
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value, status: int = 200) -> None:
            self._send(json.dumps(value), "application/json", status)

        def _ours(self) -> bool:
            """Refuse a web page elsewhere that points its own name at this computer."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost")

        def do_GET(self):
            if not self._ours():
                return self._json({"error": "not allowed"}, 403)
            kind, _, rest = self.path.split("?")[0].lstrip("/").partition("/")
            try:
                if kind == "" and not rest:
                    return self._send(PAGE.read_text(), "text/html; charset=utf-8")
                if kind == "review":
                    with review.lock:
                        return self._json({k: v for k, v in review.data.items() if k != "log"})
                if kind in ("crop", "thumb"):
                    return self._send((review.out / f"{kind}s" / f"{int(rest)}.jpg").read_bytes(), "image/jpeg")
                if kind == "photo":
                    path = review.path(int(rest))  # only photos of this review, by number
                    if path.suffix.lower() in (".tif", ".tiff"):  # most browsers cannot show these
                        from PIL import Image, ImageOps

                        buffer = io.BytesIO()
                        with Image.open(path) as opened:
                            ImageOps.exif_transpose(opened).convert("RGB").save(buffer, "JPEG", quality=92)
                        return self._send(buffer.getvalue(), "image/jpeg")
                    return self._send(path.read_bytes(), "image/png" if path.suffix.lower() == ".png" else "image/jpeg")
                if kind == "confirmed.geojson":
                    with review.lock:
                        found = review.geojson()
                    return self._send(json.dumps(found, indent=1), "application/geo+json", download="confirmed.geojson")
                if kind == "all-flags.csv":
                    with review.lock:
                        table = review.csv()
                    return self._send(table, "text/csv; charset=utf-8", download="all-flags.csv")
            except (ValueError, OSError):
                pass
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            # another site's form cannot send JSON without asking first, so this also blocks forged requests
            if not self._ours() or self.headers.get("Content-Type") != "application/json":
                return self._json({"error": "not allowed"}, 403)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length < 10_000:
                    raise ValueError("bad request size")
                body = json.loads(self.rfile.read(length))
                if self.path == "/decide":
                    review.decide(body["flag"], body["status"])
                    return self._json({"ok": True})
                if self.path == "/mark":
                    return self._json(review.mark(body["photo"], float(body["x"]), float(body["y"])))
                if self.path == "/looked-through":
                    review.looked_through(body["photo"], body["done"])
                    return self._json({"ok": True})
            except (ValueError, KeyError, TypeError) as error:
                return self._json({"error": str(error)}, 400)
            except OSError as error:  # a full disk, or the photo's card was pulled out
                return self._json({"error": f"not saved: {error.strerror or error}"}, 500)
            self._json({"error": "not found"}, 404)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
